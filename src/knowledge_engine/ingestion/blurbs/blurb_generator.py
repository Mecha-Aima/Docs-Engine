"""
Contextual blurb generation (DOC-9).

Each segment gets a short 1-2 sentence blurb so that when Graphiti's
extractor looks at the segment in isolation later, it still has enough
context to know what it's about.

This module intentionally keeps the LLM path "real" when the pipeline asks
for LLM blurbs: no local heuristic short-circuit, no remote fallback, and no
silent degradation. If the local model cannot produce a blurb, the failure
should be visible so we can fix the prompt/provider instead of masking the
problem.
"""

from __future__ import annotations

import asyncio
import logging
import random
from pathlib import Path
from typing import Any

import openai

from knowledge_engine.ingestion.segmentation.chunker import Segment, SegmentType, should_skip_extraction
from knowledge_engine.config import _is_local_base_url

logger = logging.getLogger(__name__)


def _chunk_text(chunk: Any) -> str:
    return getattr(chunk, "text", "") if hasattr(chunk, "text") else chunk.get("text", "")


def _chunk_id(chunk: Any) -> str:
    if hasattr(chunk, "segment_id"):
        return str(getattr(chunk, "segment_id"))
    if isinstance(chunk, dict):
        return str(chunk.get("id", "Unknown"))
    return "Unknown"


def _chunk_type(chunk: Any) -> Any:
    return getattr(chunk, "segment_type", None) if hasattr(chunk, "segment_type") else chunk.get("segment_type") if isinstance(chunk, dict) else None


def generate_blurb_heuristic(segment: Segment, doc_title: str, preceding_heading: str = "") -> str:
    """
    No LLM needed. Builds a blurb from structural context alone.
    Used only when the caller explicitly opts out of LLM blurbs.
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


def generate_blurbs_for_document(
    segments: list[Segment],
    doc_title: str,
    use_llm: bool = False,
    llm_client=None,
) -> dict:
    """Explicit heuristic-only fallback path for non-LLM mode."""
    blurbs = {}
    current_heading = ""
    for seg in segments:
        if seg.segment_type == SegmentType.HEADING:
            current_heading = seg.text.strip()
        blurbs[seg.segment_id] = generate_blurb_heuristic(seg, doc_title, current_heading)
    return blurbs


class BlurbGenerator:
    """
    LLM-backed contextual blurb generator for ingestion.

    This class is designed to exercise the configured local model directly.
    It does not silently fall back to heuristic blurbs or alternate providers
    when the local model misbehaves; failures are surfaced so the prompt,
    provider, or model configuration can be corrected.
    """

    def __init__(self, api_key: str = "", model: str = ""):
        from knowledge_engine.config import get_llm_client, get_settings

        settings = get_settings()
        self.primary_client = get_llm_client()
        self.primary_model = model or settings.llm_model or "openai/gpt-4o-mini"
        self.is_local_provider = settings.llm_provider.lower() == "lmstudio" or _is_local_base_url(settings.llm_base_url)
        configured_limit = getattr(settings, "blurb_concurrency_limit", 5)
        self.concurrency_limit = 1 if self.is_local_provider else configured_limit
        self.semaphore: asyncio.Semaphore | None = None
        self.skip_min_chars = getattr(settings, "skip_extraction_min_chars", 50)
        self.skip_min_words = getattr(settings, "skip_extraction_min_words", 8)

        prompt_path = Path(__file__).parent / "blurb_prompt.txt"
        if prompt_path.exists():
            with open(prompt_path, encoding="utf-8") as f:
                self.template = f.read()
        else:
            self.template = (
                "Document title: {{DOCUMENT_TITLE}}\n"
                "Section heading: {{SECTION_HEADING}}\n"
                "Chunk:\n{{CHUNK_TEXT}}\n\n"
                "Write a concise 1-2 sentence contextual blurb in plain English."
            )

    def _derive_document_title(self, full_text: str) -> str:
        for line in full_text.splitlines():
            candidate = line.strip().lstrip("#").strip()
            if candidate:
                return candidate[:120]
        return "Untitled document"

    def _build_prompt(self, chunk_text: str, document_title: str, section_heading: str, repair: bool = False) -> str:
        safe_chunk_text = chunk_text.strip() or (
            "This segment has little or no body text. Describe its role using the document title and current section heading."
        )
        prompt = self.template
        prompt = prompt.replace("{{DOCUMENT_TITLE}}", document_title)
        prompt = prompt.replace("{{SECTION_HEADING}}", section_heading or "None")
        prompt = prompt.replace("{{CHUNK_TEXT}}", safe_chunk_text[:6000])
        if repair:
            prompt += (
                "\n\nImportant: your previous answer was empty. "
                "Return exactly one short paragraph of 1-2 sentences and nothing else."
            )
        return prompt

    async def _generate_single_blurb(
        self,
        chunk: Any,
        document_title: str,
        section_heading: str,
    ) -> tuple[str, str]:
        async with self.semaphore:
            chunk_text = _chunk_text(chunk)
            chunk_id = _chunk_id(chunk)
            max_attempts = 3
            base_delay = 1.0
            # LFM2.5 (and other local "thinking" models served by LM Studio) emit a
            # chain-of-thought into `reasoning_content` before ever writing to
            # `content`. A small max_tokens budget gets consumed entirely by that
            # reasoning pass, so `content` comes back empty with
            # finish_reason == "length" even though the model is working correctly.
            # Verified against the live LM Studio endpoint: a moderate chunk needs
            # ~700-900 total tokens (mostly reasoning) before `content` appears.
            # Growing the budget on retry — not the prompt — is what fixes it.
            token_budgets = (1536, 2560, 3584)

            for attempt in range(max_attempts):
                try:
                    prompt = self._build_prompt(
                        chunk_text,
                        document_title,
                        section_heading,
                        repair=(attempt > 0),
                    )
                    logger.debug(
                        "[BlurbGenerator] chunk=%s attempt=%s/%s prompt_chars=%s chunk_preview=%r",
                        chunk_id,
                        attempt + 1,
                        max_attempts,
                        len(prompt),
                        chunk_text[:200],
                    )
                    response = await self.primary_client.chat.completions.create(
                        model=self.primary_model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.0,
                        max_tokens=token_budgets[attempt],
                    )
                    message = response.choices[0].message
                    blurb_text = (message.content or "").strip()
                    if blurb_text:
                        return chunk_id, blurb_text

                    finish_reason = response.choices[0].finish_reason
                    reasoning_len = len(getattr(message, "reasoning_content", None) or "")
                    logger.warning(
                        "[BlurbGenerator] Empty blurb for chunk %s on attempt %s/%s "
                        "(finish_reason=%s, reasoning_chars=%s, token_budget=%s); retrying.",
                        chunk_id,
                        attempt + 1,
                        max_attempts,
                        finish_reason,
                        reasoning_len,
                        token_budgets[attempt],
                    )
                    if attempt == max_attempts - 1:
                        raise RuntimeError(
                            f"Model returned an empty blurb for chunk {chunk_id} after {max_attempts} "
                            f"attempts (last finish_reason={finish_reason!r}, "
                            f"last token_budget={token_budgets[attempt]})."
                        )
                except openai.AuthenticationError:
                    raise
                except (openai.RateLimitError, openai.InternalServerError) as retry_err:
                    if attempt == max_attempts - 1:
                        raise RuntimeError(
                            f"Primary LLM retries exhausted for chunk {chunk_id}: {retry_err}"
                        ) from retry_err
                    jitter = random.uniform(0, 1)
                    await asyncio.sleep(base_delay * (2**attempt) + jitter)
                except Exception as exc:
                    raise RuntimeError(f"Primary LLM call failed for chunk {chunk_id}: {exc}") from exc

            raise RuntimeError(f"Unable to generate blurb for chunk {chunk_id}.")

    async def generate_blurbs(self, chunks: list[Any], full_document_text: str) -> dict[str, str]:
        if self.semaphore is None:
            self.semaphore = asyncio.Semaphore(self.concurrency_limit)

        document_title = self._derive_document_title(full_document_text)
        tasks: list[asyncio.Task[tuple[str, str]]] = []
        results_direct: dict[str, str] = {}
        current_heading = ""
        skipped = 0

        for chunk in chunks:
            seg_type = _chunk_type(chunk)
            if seg_type == SegmentType.HEADING:
                current_heading = _chunk_text(chunk).strip()

            # Segments that pipeline.py's own should_skip_extraction() will exclude
            # from Graphiti submission (headings, page furniture, captions,
            # micro-fragments) never reach the graph, so a real local-model blurb
            # call for them is pure wasted latency on a serial local inference path.
            # This mirrors the exact filter the pipeline already applies downstream
            # — it does not skip generating blurbs for any content that is actually
            # ingested.
            if isinstance(chunk, Segment) and should_skip_extraction(
                chunk, min_chars=self.skip_min_chars, min_words=self.skip_min_words
            ):
                results_direct[_chunk_id(chunk)] = ""
                skipped += 1
                continue

            tasks.append(
                asyncio.create_task(
                    self._generate_single_blurb(
                        chunk=chunk,
                        document_title=document_title,
                        section_heading=current_heading,
                    )
                )
            )

        if skipped:
            logger.info(
                "[BlurbGenerator] Skipped %s non-extractable segment(s) (headings/furniture/"
                "captions/micro-fragments); requesting real blurbs for %s segment(s).",
                skipped,
                len(tasks),
            )

        if tasks:
            async_results = await asyncio.gather(*tasks)
            results_direct.update(dict(async_results))

        return results_direct
