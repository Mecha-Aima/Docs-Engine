"""
Contextual blurb generation (DOC-9).

Each Segment gets a short 1-2 sentence blurb so that when Graphiti's
extractor looks at the segment in isolation later, it still has enough
context to know what it's about (which document/section it came from, what
it's discussing) instead of e.g. a bare table with no idea what it's a
table OF.

Two modes:
  - generate_blurb_heuristic(): free, instant, no LLM call — good enough to
    get the pipeline working end-to-end and to unblock the DOC-11/12
    orchestrator before an LLM budget/key is sorted out.
  - BlurbGenerator: Leverages heavily cached OpenRouter/Anthropic calls 
    for extremely cheap, production-ready Context Generation.
"""

from __future__ import annotations

import asyncio
import logging
import random
from pathlib import Path
from typing import Any

import openai

from knowledge_engine.ingestion.segmentation.chunker import Segment, SegmentType

logger = logging.getLogger(__name__)

def generate_blurb_heuristic(segment: Segment, doc_title: str, preceding_heading: str = "") -> str:
    """
    No LLM needed. Builds a blurb from structural context alone.
    """
    where = f"\"{doc_title}\""
    if preceding_heading and preceding_heading != segment.text.strip():
        where += f", section \"{preceding_heading}\""

    if segment.segment_type == SegmentType.TABLE:
        return f"A table from {where}."
    if segment.segment_type == SegmentType.FIGURE:
        return f"A figure from {where}: {segment.text[:120]}"
    if segment.segment_type == SegmentType.HEADING:
        return f"Section heading from {where}."
    
    snippet = segment.text.strip().replace("\n", " ")[:100]
    return f"From {where}: {snippet}{'...' if len(segment.text) > 100 else ''}"

def generate_blurbs_for_document(segments: list[Segment], doc_title: str, use_llm: bool = False, llm_client=None) -> dict:
    """Fallback dict builder for generic integration."""
    blurbs = {}
    current_heading = ""
    for seg in segments:
        if seg.segment_type == SegmentType.HEADING:
            current_heading = seg.text.strip()
        blurbs[seg.segment_id] = generate_blurb_heuristic(seg, doc_title, current_heading)
    return blurbs

class BlurbGenerator:
    """
    Contextual Blurb generator that leverages LLM prompt caching 
    to situate segments within their parent document. (DOC-9)
    Includes automatic fallback to NVIDIA NIM (FALLBACK_API_KEY) if rate limits occur.
    """
    def __init__(self, api_key: str = "", model: str = ""):
        from knowledge_engine.config import get_fallback_llm_client, get_llm_client, get_settings
        
        settings = get_settings()
        self.primary_client = get_llm_client()
        self.fallback_client = get_fallback_llm_client()
        
        self.primary_model = model or settings.llm_model or "openai/gpt-4o-mini"
        self.fallback_model = getattr(settings, "fallback_llm_model", "meta/llama-3.3-70b-instruct")
        
        self.concurrency_limit = getattr(settings, "blurb_concurrency_limit", 5)
        self.semaphore = None
        
        prompt_path = Path(__file__).parent / "blurb_prompt.txt"
        if prompt_path.exists():
            with open(prompt_path, encoding="utf-8") as f:
                self.template = f.read()
        else:
            self.template = "Document: {{WHOLE_DOCUMENT}}\nChunk: {{CHUNK_TEXT}}\nWrite a 1-sentence context blurb."

    async def _generate_document_summary(self, full_text: str) -> str:
        """Hierarchical Roll-up: Compress the document context into a dense 200-word proxy to radically slash API input tokens."""
        prompt = f"Summarize the core topics and context of the following document in exactly 200 words. This will be used as a context anchor for chunks.\n\nDOCUMENT:\n{full_text[:50000]}"
        try:
            logger.info("[BlurbGenerator] Generating hierarchical context roll-up proxy summary for massive document...")
            response = await self.primary_client.chat.completions.create(
                model=self.primary_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=300
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.warning(f"[BlurbGenerator] Summary roll-up failed ({e}). Defaulting to full text payload.")
            return full_text

    async def _generate_single_blurb(self, chunk: Any, full_document_text: str) -> tuple[str, str]:
        async with self.semaphore:
            chunk_text = getattr(chunk, "text", "") if hasattr(chunk, "text") else chunk.get("text", "")
            chunk_id = getattr(chunk, "segment_id", "Unknown") if hasattr(chunk, "segment_id") else chunk.get("id", "Unknown")
            prompt = self.template.replace("{{WHOLE_DOCUMENT}}", full_document_text).replace("{{CHUNK_TEXT}}", chunk_text)
            
            # 1. Try primary client with exponential backoff
            max_attempts = 3
            base_delay = 1.0
            
            for attempt in range(max_attempts):
                try:
                    response = await self.primary_client.chat.completions.create(
                        model=self.primary_model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.0,
                        max_tokens=150
                    )
                    blurb_text = response.choices[0].message.content.strip()
                    if blurb_text:
                        return (chunk_id, blurb_text)
                    break
                except openai.AuthenticationError as auth_err:
                    logger.warning(f"[BlurbGenerator] Primary LLM Authentication failed for chunk {chunk_id}: {auth_err}. Failing fast.")
                    break
                except (openai.RateLimitError, openai.InternalServerError) as retry_err:
                    if attempt == max_attempts - 1:
                        logger.warning(f"[BlurbGenerator] Primary LLM retries exhausted for chunk {chunk_id} ({retry_err}). Attempting NVIDIA NIM fallback...")
                        break
                    jitter = random.uniform(0, 1)
                    delay = base_delay * (2 ** attempt) + jitter
                    await asyncio.sleep(delay)
                except Exception as primary_err:
                    logger.warning(f"[BlurbGenerator] Primary LLM call failed for chunk {chunk_id} ({primary_err}). Attempting NVIDIA NIM fallback...")
                    break
    
            # 2. Try NVIDIA NIM fallback client
            try:
                response = await self.fallback_client.chat.completions.create(
                    model=self.fallback_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=150
                )
                blurb_text = response.choices[0].message.content.strip()
                if blurb_text:
                    return (chunk_id, blurb_text)
            except Exception as fallback_err:
                logger.warning(f"[BlurbGenerator] Fallback NVIDIA NIM call failed for chunk {chunk_id} ({fallback_err}). Using structural heuristic fallback.")
    
            # 3. Final structural heuristic fallback
            heuristic_blurb = generate_blurb_heuristic(chunk, doc_title=chunk_id)
            return (chunk_id, heuristic_blurb)

    async def generate_blurbs(self, chunks: list[Any], full_document_text: str) -> dict[str, str]:
        if self.semaphore is None:
            self.semaphore = asyncio.Semaphore(self.concurrency_limit)
            
        # Optimization: Hierarchical Context Roll-up
        # Shrink massive documents down to a small contextual proxy to save thousands of tokens on every chunk prompt
        context_payload = full_document_text
        if len(full_document_text) > 4000:
            context_payload = await self._generate_document_summary(full_document_text)

        from knowledge_engine.config import get_settings
        from knowledge_engine.ingestion.segmentation.chunker import should_skip_extraction

        settings = get_settings()
        min_chars = getattr(settings, "skip_extraction_min_chars", 50)
        min_words = getattr(settings, "skip_extraction_min_words", 8)

        tasks = []
        results_direct: dict[str, str] = {}
        current_heading = ""

        for chunk in chunks:
            seg_type = getattr(chunk, "segment_type", None)
            if seg_type == SegmentType.HEADING:
                current_heading = getattr(chunk, "text", "").strip()

            chunk_id = getattr(chunk, "segment_id", None) or (chunk.get("id") if isinstance(chunk, dict) else "Unknown")

            if should_skip_extraction(chunk, min_chars=min_chars, min_words=min_words):
                doc_title = str(chunk_id).split("-seg-")[0] if "-seg-" in str(chunk_id) else str(chunk_id)
                results_direct[str(chunk_id)] = generate_blurb_heuristic(chunk, doc_title=doc_title, preceding_heading=current_heading)
            else:
                tasks.append(self._generate_single_blurb(chunk, context_payload))

        if tasks:
            async_results = await asyncio.gather(*tasks)
            results_direct.update(dict(async_results))

        return results_direct

