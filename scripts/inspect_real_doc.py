"""
One-off script to test the real segmentation pipeline against a real
document (not the fake one in test_smoke.py). Run once per new sample
doc, to sanity-check chunker.py against Docling's real output shape.

Usage:
    uv run python scripts/inspect_real_doc.py path/to/your/file.pdf
"""

import os
import sys
import warnings

# Suppress PyTorch JIT and Transformers compiler warnings
os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
warnings.filterwarnings("ignore")

from docling.document_converter import DocumentConverter

from knowledge_engine.ingestion.segmentation.chunker import LayoutSegmenter
from knowledge_engine.ingestion.blurbs.blurb_generator import generate_blurbs_for_document
from knowledge_engine.ingestion.metadata import build_episodes, GLAGLStage


def main(path: str):
    print(f"Parsing {path} with Docling...")
    doc = DocumentConverter().convert(path).document

    print("\n--- RAW DOCLING ITEMS (first 15) ---")
    for i, (item, level) in enumerate(doc.iterate_items()):
        if i >= 15:
            print("... (truncated)")
            break
        label = getattr(item, "label", None)
        text = getattr(item, "text", "")
        print(f"  level={level} label={label!r} text={text[:60]!r}")

    print("\n--- SEGMENTS ---")
    segments = LayoutSegmenter().segment(doc, doc_id="test-doc")
    print(f"Produced {len(segments)} segments")

    from collections import Counter
    counts = Counter(s.segment_type.value for s in segments)
    print(f"By type: {dict(counts)}")

    print("\n--- TABLES + FIGURES (with any linked captions) ---")
    tf_segments = [s for s in segments if s.segment_type.value in ("table", "figure")]
    print(f"Found {len(tf_segments)} table/figure segments")
    for s in tf_segments[:10]:
        print(f"  [{s.segment_type.value}] page={s.page_no} caption_ids={s.caption_ids}")
        print(f"    content: {s.text[:100]!r}")

    print("\n--- FIRST 15 SEGMENTS (unfiltered) ---")
    for s in segments[:15]:
        print(f"  [{s.segment_type.value}] page={s.page_no} caption_of={s.caption_of} text={s.text[:60]!r}")

    print("\n--- EPISODES (with blurbs) ---")
    blurbs = generate_blurbs_for_document(segments, doc_title=path.split("/")[-1])
    episodes = build_episodes(
        segments,
        region="TEST",
        gl_agl_stage=GLAGLStage.GL,
        source_doc=path,
        blurbs_by_segment_id=blurbs,
    )
    for ep in episodes[:5]:
        print(f"  {ep.episode_id}: {ep.blurb!r}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: uv run python scripts/inspect_real_doc.py path/to/file.pdf")
        sys.exit(1)
    main(sys.argv[1])