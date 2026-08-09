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
  - generate_blurb_llm(): calls the shared LLM client from config.py for a
    real, higher-quality blurb. Swap this in once config.py (DOC-16/32) is
    ready — the function signature is designed to be a drop-in replacement.
"""

from __future__ import annotations

from knowledge_engine.ingestion.segmentation.chunker import Segment, SegmentType


def generate_blurb_heuristic(segment: Segment, doc_title: str, preceding_heading: str = "") -> str:
    """
    No LLM needed. Builds a blurb from structural context alone:
    doc title + nearest heading + segment type.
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
    # paragraph
    snippet = segment.text.strip().replace("\n", " ")[:100]
    return f"From {where}: {snippet}{'...' if len(segment.text) > 100 else ''}"


def generate_blurb_llm(segment: Segment, doc_title: str, preceding_heading: str, llm_client) -> str:
    """
    llm_client: whatever shared client config.py exposes (e.g. an OpenAI-
    compatible or Anthropic client). Kept generic on purpose so this
    doesn't hard-code a provider before config.py (DOC-16/32) is settled —
    coordinate the exact client interface with whoever owns that file.
    """
    prompt = (
        f"Write ONE short sentence (max 25 words) of context for this excerpt "
        f"from the document \"{doc_title}\""
        + (f", section \"{preceding_heading}\"" if preceding_heading else "")
        + f":\n\n{segment.text[:500]}\n\n"
        "Only output the sentence, nothing else."
    )
    # Example call shape — adjust to match config.py's actual client:
    # response = llm_client.generate(prompt=prompt, max_tokens=60)
    # return response.text.strip()
    raise NotImplementedError(
        "Wire this up to config.py's LLM client once it's available. "
        "Use generate_blurb_heuristic() until then."
    )


def generate_blurbs_for_document(
    segments: list[Segment],
    doc_title: str,
    use_llm: bool = False,
    llm_client=None,
) -> dict:
    """Returns {segment_id: blurb} for every segment, tracking the most recent heading."""
    blurbs = {}
    current_heading = ""
    for seg in segments:
        if seg.segment_type == SegmentType.HEADING:
            current_heading = seg.text.strip()

        if use_llm:
            blurbs[seg.segment_id] = generate_blurb_llm(seg, doc_title, current_heading, llm_client)
        else:
            blurbs[seg.segment_id] = generate_blurb_heuristic(seg, doc_title, current_heading)

    return blurbs