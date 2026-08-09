"""
Pytest suite for layout-aware segmentation (DOC-8) and metadata-tagged
episode construction (DOC-9/DOC-10).

Uses a fake DoclingDocument (no real Docling/PDF needed) so this runs
fast and without external dependencies -- same fixture data as
test_smoke.py, just with real assertions instead of prints.
"""

from types import SimpleNamespace

import pytest

from knowledge_engine.ingestion.segmentation.chunker import LayoutSegmenter, SegmentType
from knowledge_engine.ingestion.blurbs.blurb_generator import generate_blurbs_for_document
from knowledge_engine.ingestion.metadata import build_episodes, GLAGLStage


def _fake_item(label, text, page_no=1):
    return SimpleNamespace(label=label, text=text, prov=[SimpleNamespace(page_no=page_no)])


class _FakeDoc:
    """Mimics DoclingDocument.iterate_items() just enough for tests."""

    def __init__(self, items):
        self._items = items  # list of (item, level)

    def iterate_items(self):
        return iter(self._items)


@pytest.fixture
def fake_doc():
    return _FakeDoc([
        (_fake_item("title", "Q3 Regional Performance"), 0),
        (_fake_item("section_header", "Revenue Overview"), 1),
        (_fake_item("paragraph", "Revenue grew 12% quarter over quarter across all regions."), 2),
        (_fake_item("table", "| Region | Revenue |\n|---|---|\n| APAC | $4.2M |"), 2),
        (_fake_item("paragraph", "Table 1: APAC leads regional growth."), 2),
    ])


@pytest.fixture
def fake_doc_with_figure():
    return _FakeDoc([
        (_fake_item("title", "Q3 Regional Performance"), 0),
        (_fake_item("picture", ""), 1),
        (_fake_item("paragraph", "Figure 1: APAC revenue trend line."), 1),
    ])


@pytest.fixture
def segments(fake_doc):
    return LayoutSegmenter().segment(fake_doc, doc_id="q3-report")


# --- Segmentation (DOC-8) ---------------------------------------------------

def test_segment_count(segments):
    assert len(segments) == 5


def test_segment_types_in_order(segments):
    types = [s.segment_type for s in segments]
    assert types == [
        SegmentType.HEADING,
        SegmentType.HEADING,
        SegmentType.PARAGRAPH,
        SegmentType.TABLE,
        SegmentType.PARAGRAPH,
    ]


def test_table_kept_as_single_intact_unit(segments):
    table_segs = [s for s in segments if s.segment_type == SegmentType.TABLE]
    assert len(table_segs) == 1
    # the whole markdown table survives as ONE segment, not split by row
    assert "APAC" in table_segs[0].text
    assert "$4.2M" in table_segs[0].text


def test_caption_linked_to_table(segments):
    """Acceptance criterion: preserve cross-references (captions-to-figures)."""
    table_seg = next(s for s in segments if s.segment_type == SegmentType.TABLE)
    caption_seg = next(s for s in segments if s.text.startswith("Table 1:"))

    assert caption_seg.caption_of == table_seg.segment_id
    assert caption_seg.segment_id in table_seg.caption_ids


def test_caption_linked_to_figure(fake_doc_with_figure):
    """Same acceptance criterion as the table test, but for figures."""
    segments = LayoutSegmenter().segment(fake_doc_with_figure, doc_id="fig-doc")
    figure_seg = next(s for s in segments if s.segment_type == SegmentType.FIGURE)
    caption_seg = next(s for s in segments if s.text.startswith("Figure 1:"))

    assert caption_seg.caption_of == figure_seg.segment_id
    assert caption_seg.segment_id in figure_seg.caption_ids


def test_order_index_preserves_reading_order(segments):
    indices = [s.order_index for s in segments]
    assert indices == sorted(indices)


# --- Metadata-tagged episodes (DOC-9 / DOC-10) ------------------------------

def test_every_segment_becomes_an_episode(segments):
    blurbs = generate_blurbs_for_document(segments, doc_title="Q3 Regional Performance")
    episodes = build_episodes(
        segments,
        region="APAC",
        gl_agl_stage=GLAGLStage.GL,
        source_doc="q3_report.pdf",
        blurbs_by_segment_id=blurbs,
    )
    assert len(episodes) == len(segments)


def test_episode_carries_required_metadata(segments):
    blurbs = generate_blurbs_for_document(segments, doc_title="Q3 Regional Performance")
    episodes = build_episodes(
        segments,
        region="APAC",
        gl_agl_stage=GLAGLStage.GL,
        source_doc="q3_report.pdf",
        blurbs_by_segment_id=blurbs,
    )
    for ep in episodes:
        assert ep.metadata.region == "APAC"
        assert ep.metadata.gl_agl_stage == GLAGLStage.GL
        assert ep.metadata.source_doc == "q3_report.pdf"
        assert ep.metadata.timestamp  # non-empty ISO string
        assert ep.blurb  # every episode has a contextual blurb


def test_episode_caption_link_survives_into_episode(segments):
    """The caption_of relationship on Segment should carry through to Episode.caption_ids."""
    blurbs = generate_blurbs_for_document(segments, doc_title="Q3 Regional Performance")
    episodes = build_episodes(
        segments,
        region="APAC",
        gl_agl_stage=GLAGLStage.GL,
        source_doc="q3_report.pdf",
        blurbs_by_segment_id=blurbs,
    )
    table_ep = next(e for e in episodes if e.segment_type == "table")
    assert len(table_ep.caption_ids) == 1


def test_graphiti_payload_shape(segments):
    """Sanity-check the payload has the fields Graphiti's add_episode() expects."""
    blurbs = generate_blurbs_for_document(segments, doc_title="Q3 Regional Performance")
    episodes = build_episodes(
        segments,
        region="APAC",
        gl_agl_stage=GLAGLStage.GL,
        source_doc="q3_report.pdf",
        blurbs_by_segment_id=blurbs,
    )
    payload = episodes[0].to_graphiti_payload()
    assert set(payload.keys()) == {"name", "episode_body", "source", "group_id", "reference_time"}
    assert payload["group_id"] == "APAC"
    assert payload["episode_body"].startswith(episodes[0].blurb)