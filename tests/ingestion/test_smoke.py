"""
Smoke test — doesn't need real Docling installed. Fakes a minimal
DoclingDocument-like object so you can confirm segmentation -> blurbs ->
metadata all wire together, before you touch a real PDF.

Run with:  python -m ingestion.test_smoke   (from src/knowledge_engine/)
"""

from types import SimpleNamespace

from knowledge_engine.ingestion.blurbs.blurb_generator import generate_blurbs_for_document
from knowledge_engine.ingestion.metadata import GLAGLStage, build_episodes
from knowledge_engine.ingestion.segmentation.chunker import LayoutSegmenter


def _fake_item(label, text, page_no=1):
    return SimpleNamespace(label=label, text=text, prov=[SimpleNamespace(page_no=page_no)])


class _FakeDoc:
    """Mimics DoclingDocument.iterate_items() just enough for the smoke test."""

    def __init__(self, items):
        self._items = items  # list of (item, level)

    def iterate_items(self):
        return iter(self._items)


def main():
    fake_doc = _FakeDoc(
        [
            (_fake_item("title", "Q3 Regional Performance"), 0),
            (_fake_item("section_header", "Revenue Overview"), 1),
            (
                _fake_item(
                    "paragraph", "Revenue grew 12% quarter over quarter across all regions."
                ),
                2,
            ),
            (_fake_item("table", "| Region | Revenue |\n|---|---|\n| APAC | $4.2M |"), 2),
            (_fake_item("paragraph", "Table 1: APAC leads regional growth."), 2),
        ]
    )

    segments = LayoutSegmenter().segment(fake_doc, doc_id="q3-report")
    print(f"Segments produced: {len(segments)}")
    for s in segments:
        print(f"  [{s.segment_type.value}] {s.text[:50]!r} (caption_of={s.caption_of})")

    blurbs = generate_blurbs_for_document(segments, doc_title="Q3 Regional Performance")
    episodes = build_episodes(
        segments,
        region="APAC",
        gl_agl_stage=GLAGLStage.GL,
        source_doc="q3_report.pdf",
        blurbs_by_segment_id=blurbs,
    )

    print(f"\nEpisodes produced: {len(episodes)}")
    for ep in episodes:
        print(f"  {ep.episode_id}: blurb={ep.blurb!r}")
        print(f"    graphiti payload: {ep.to_graphiti_payload()}")


if __name__ == "__main__":
    main()
