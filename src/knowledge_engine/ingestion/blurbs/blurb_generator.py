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
import os
import asyncio
import logging
from pathlib import Path
from typing import List, Dict, Any
from openai import AsyncOpenAI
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
    """
    def __init__(self, api_key: str = None, model: str = "openai/gpt-4o-mini"):
        api_key = api_key or os.getenv("OPENROUTER_API_KEY") 
        if not api_key:
            logger.warning("[WARNING] No OPENROUTER_API_KEY found in environment variables.")
            
        self.client = AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key or "DUMMY_KEY"
        )
        self.model = model
        
        prompt_path = Path(__file__).parent / "blurb_prompt.txt"
        if prompt_path.exists():
            with open(prompt_path, "r", encoding="utf-8") as f:
                self.template = f.read()
        else:
            self.template = "Document: {{WHOLE_DOCUMENT}}\nChunk: {{CHUNK_TEXT}}\nWrite a 1-sentence context blurb."
                
    async def _generate_single_blurb(self, chunk: Any, full_document_text: str) -> tuple[str, str]:
        chunk_text = getattr(chunk, "text", "") if hasattr(chunk, "text") else chunk.get("text", "")
        chunk_id = getattr(chunk, "segment_id", "Unknown") if hasattr(chunk, "segment_id") else chunk.get("id", "Unknown")
        prompt = self.template.replace("{{WHOLE_DOCUMENT}}", full_document_text).replace("{{CHUNK_TEXT}}", chunk_text)
        
        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=150
            )
            return (chunk_id, response.choices[0].message.content.strip())
        except Exception as e:
            logger.error(f"Failed to generate blurb for chunk {chunk_id}: {e}")
            return (chunk_id, "")

    async def generate_blurbs(self, chunks: List[Any], full_document_text: str) -> Dict[str, str]:
        tasks = [self._generate_single_blurb(chunk, full_document_text) for chunk in chunks]
        results = await asyncio.gather(*tasks)
        return dict(results)