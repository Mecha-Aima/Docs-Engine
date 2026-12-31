"""
Pytest suite for layout-aware segmentation (DOC-8) and metadata-tagged
episode construction (DOC-9/DOC-10).

Uses a fake DoclingDocument (no real Docling/PDF needed) so this runs
fast and without external dependencies -- same fixture data as
test_smoke.py, just with real assertions instead of prints.
"""

from types import SimpleNamespace

import pytest

from knowledge_engine.ingestion.blurbs.blurb_generator import generate_blurbs_for_document
from knowledge_engine.ingestion.metadata import GLAGLStage, build_episodes
from knowledge_engine.ingestion.segmentation.chunker import LayoutSegmenter, SegmentType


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
    return _FakeDoc(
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


@pytest.fixture
def fake_doc_with_figure():
    return _FakeDoc(
        [
            (_fake_item("title", "Q3 Regional Performance"), 0),
            (_fake_item("picture", ""), 1),
            (_fake_item("paragraph", "Figure 1: APAC revenue trend line."), 1),
        ]
    )


def _fake_item_with_captions(label, text, captions, page_no=1):
    """A fake Docling item that carries a native .captions reference list."""
    return SimpleNamespace(
        label=label, text=text, captions=captions, prov=[SimpleNamespace(page_no=page_no)]
    )


@pytest.fixture
def fake_doc_native_caption():
    """Table whose caption is linked via Docling's native .captions reference."""
    caption_item = _fake_item("caption", "Table 2: Regional breakdown by quarter")
    table_item = _fake_item_with_captions(
        "table",
        "| Region | Q1 |\n|---|---|\n| APAC | 10 |",
        captions=[caption_item],
    )
    # The caption item is part of the document's items (as in real Docling),
    # and the table's .captions list references it.
    return _FakeDoc(
        [
            (_fake_item("title", "Q3 Report"), 0),
            (table_item, 1),
            (caption_item, 1),
        ]
    )


@pytest.fixture
def fake_doc_exhibit_caption():
    """Table whose caption uses a broader marker ('Exhibit 1: ...')."""
    return _FakeDoc(
        [
            (_fake_item("title", "Annual Report"), 0),
            (_fake_item("table", "| Item | Value |\n|---|---|\n| A | 1 |"), 1),
            (_fake_item("paragraph", "Exhibit 1: Consolidated financial statements."), 1),
        ]
    )


@pytest.fixture
def fake_doc_no_caption():
    """Figure with no nearby caption text at all (embedded image)."""
    return _FakeDoc(
        [
            (_fake_item("title", "Report"), 0),
            (_fake_item("picture", ""), 1),
            (_fake_item("paragraph", "Revenue grew across all regions in Q3."), 1),
        ]
    )


@pytest.fixture
def fake_doc_fragmented_markdown():
    """Reproduces Docling's Markdown backend fragmenting one sentence into
    several TextItems (one per inline-format run: bold, hyperlink, etc.)."""
    return _FakeDoc(
        [
            (_fake_item("title", "GitLab Handbook"), 0),
            (_fake_item("paragraph", "The"), 1),
            (_fake_item("paragraph", "GitLab Handbook"), 1),
            (
                _fake_item(
                    "paragraph", "is the single source of truth for how we operate at GitLab..."
                ),
                1,
            ),
            (_fake_item("paragraph", "value of transparency"), 1),
            (_fake_item("paragraph", ", the GitLab Handbook is entirely open to the world..."), 1),
        ]
    )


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


# --- Caption-linking refinements (GAP 1) ------------------------------------


def test_caption_linked_via_native_captions_reference(fake_doc_native_caption):
    """Docling's native .captions reference list should be honored."""
    segments = LayoutSegmenter().segment(fake_doc_native_caption, doc_id="native")
    table_seg = next(s for s in segments if s.segment_type == SegmentType.TABLE)
    assert len(table_seg.caption_ids) == 1
    caption_seg = next(s for s in segments if s.text.startswith("Table 2:"))
    assert caption_seg.caption_of == table_seg.segment_id


def test_caption_linked_with_broader_markers(fake_doc_exhibit_caption):
    """'Exhibit 1: ...' style captions should link via the broadened heuristic."""
    segments = LayoutSegmenter().segment(fake_doc_exhibit_caption, doc_id="exhibit")
    table_seg = next(s for s in segments if s.segment_type == SegmentType.TABLE)
    assert len(table_seg.caption_ids) == 1
    caption_seg = next(s for s in segments if s.text.startswith("Exhibit 1:"))
    assert caption_seg.caption_of == table_seg.segment_id


def test_no_caption_leaves_caption_ids_empty(fake_doc_no_caption):
    """A figure with no nearby caption text -> caption_ids == [] (correct, not a bug)."""
    segments = LayoutSegmenter().segment(fake_doc_no_caption, doc_id="nocap")
    figure_seg = next(s for s in segments if s.segment_type == SegmentType.FIGURE)
    assert figure_seg.caption_ids == []


# --- Markdown fragmentation merge (GAP 2) -----------------------------------


def test_fragmented_markdown_paragraphs_merged(fake_doc_fragmented_markdown):
    """Consecutive short same-level paragraphs without terminal punctuation merge into one."""
    segments = LayoutSegmenter().segment(fake_doc_fragmented_markdown, doc_id="gitlab")
    paragraphs = [s for s in segments if s.segment_type == SegmentType.PARAGRAPH]
    # all 5 fragments should merge into a single logical paragraph
    assert len(paragraphs) == 1
    assert "GitLab Handbook" in paragraphs[0].text
    assert "single source of truth" in paragraphs[0].text
    assert "value of transparency" in paragraphs[0].text


def test_real_paragraph_boundary_not_merged(segments):
    """Two paragraphs separated by a table must NOT be merged."""
    # fake_doc has: ... paragraph, table, paragraph — the two paragraphs are
    # not adjacent, so they must remain separate segments.
    paragraphs = [s for s in segments if s.segment_type == SegmentType.PARAGRAPH]
    assert len(paragraphs) == 2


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
    assert {"name", "episode_body", "source", "group_id", "reference_time"}.issubset(
        set(payload.keys())
    )
    assert payload["group_id"] == "APAC"
    assert payload["episode_body"].startswith(episodes[0].blurb)
