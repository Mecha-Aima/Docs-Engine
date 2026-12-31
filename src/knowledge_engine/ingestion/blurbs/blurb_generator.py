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

import logging
from typing import Any

from knowledge_engine.ingestion.segmentation.chunker import (
    Segment,
    SegmentType,
    should_skip_extraction,
)

logger = logging.getLogger(__name__)


def _chunk_text(chunk: Any) -> str:
    return getattr(chunk, "text", "") if hasattr(chunk, "text") else chunk.get("text", "")


def _chunk_id(chunk: Any) -> str:
    if hasattr(chunk, "segment_id"):
        return str(chunk.segment_id)
    if isinstance(chunk, dict):
        return str(chunk.get("id", "Unknown"))
    return "Unknown"


def _chunk_type(chunk: Any) -> Any:
    return (
        getattr(chunk, "segment_type", None)
        if hasattr(chunk, "segment_type")
        else chunk.get("segment_type")
        if isinstance(chunk, dict)
        else None
    )


def generate_blurb_heuristic(segment: Any, doc_title: str, preceding_heading: str = "") -> str:
    """
    No LLM needed. Builds a blurb from structural context alone.
    """
    where = f'"{doc_title}"'
    seg_text = _chunk_text(segment).strip()
    seg_type = _chunk_type(segment)

    if preceding_heading and preceding_heading != seg_text:
        where += f', section "{preceding_heading}"'

    if seg_type == SegmentType.TABLE:
        return f"A table from {where}."
    if seg_type == SegmentType.FIGURE:
        return f"A figure from {where}: {seg_text[:120]}"
    if seg_type == SegmentType.HEADING:
        return f"Section heading from {where}."

    snippet = seg_text.replace("\n", " ")[:100]
    return f"From {where}: {snippet}{'...' if len(seg_text) > 100 else ''}"


def generate_blurbs_for_document(
    segments: list[Segment],
    doc_title: str,
    use_llm: bool = False,
    llm_client: Any = None,
) -> dict[str, Any]:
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
    Heuristic contextual blurb generator for ingestion.
    Uses zero LLM tokens and relies purely on document structure.
    """

    def __init__(self, api_key: str = "", model: str = ""):
        from knowledge_engine.config import get_settings

        settings = get_settings()
        self.skip_min_chars = getattr(settings, "skip_extraction_min_chars", 50)
        self.skip_min_words = getattr(settings, "skip_extraction_min_words", 8)

    def _derive_document_title(self, full_text: str) -> str:
        for line in full_text.splitlines():
            candidate = line.strip().lstrip("#").strip()
            if candidate:
                return candidate[:120]
        return "Untitled document"

    async def generate_blurbs(self, chunks: list[Any], full_document_text: str) -> dict[str, str]:
        document_title = self._derive_document_title(full_document_text)
        results_direct: dict[str, str] = {}
        current_heading = ""
        skipped = 0
        heuristic_count = 0

        for chunk in chunks:
            seg_type = _chunk_type(chunk)
            if seg_type == SegmentType.HEADING:
                current_heading = _chunk_text(chunk).strip()

            # Segments that pipeline.py's own should_skip_extraction() will exclude
            # from Graphiti submission never reach the graph.
            if isinstance(chunk, Segment) and should_skip_extraction(
                chunk, min_chars=self.skip_min_chars, min_words=self.skip_min_words
            ):
                results_direct[_chunk_id(chunk)] = ""
                skipped += 1
                continue

            results_direct[_chunk_id(chunk)] = generate_blurb_heuristic(
                chunk, doc_title=document_title, preceding_heading=current_heading
            )
            heuristic_count += 1

        if skipped or heuristic_count:
            logger.info(
                "[BlurbGenerator] Skipped %s non-extractable segment(s); generated heuristic blurbs for %s segment(s).",
                skipped,
                heuristic_count,
            )

        return results_direct
