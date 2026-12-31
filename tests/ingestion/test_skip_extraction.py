import os

import pytest

from knowledge_engine.config import get_settings
from knowledge_engine.ingestion.blurbs.blurb_generator import BlurbGenerator
from knowledge_engine.ingestion.segmentation.chunker import (
    Segment,
    SegmentType,
    should_skip_extraction,
)


def test_semaphore_limit_and_skip_settings() -> None:
    settings = get_settings()
    assert settings.semaphore_limit == 5
    assert os.environ.get("SEMAPHORE_LIMIT") == "5"
    assert settings.skip_extraction_min_chars == 50
    assert settings.skip_extraction_min_words == 8


def test_should_skip_extraction_furniture_and_headers() -> None:
    header_seg = Segment(
        segment_id="s1",
        segment_type=SegmentType.PARAGRAPH,
        text="Document Header - Page 1",
        level=0,
        page_no=1,
        order_index=0,
        docling_label="page_header",
    )
    footer_seg = Segment(
        segment_id="s2",
        segment_type=SegmentType.PARAGRAPH,
        text="Confidential Footer",
        level=0,
        page_no=1,
        order_index=1,
        docling_label="page_footer",
    )
    assert should_skip_extraction(header_seg) is True
    assert should_skip_extraction(footer_seg) is True


def test_should_skip_extraction_headings() -> None:
    heading_seg = Segment(
        segment_id="s3",
        segment_type=SegmentType.HEADING,
        text="1.2 Safety Regulations & Overview",
        level=1,
        page_no=1,
        order_index=2,
        docling_label="section_header",
    )
    title_seg = Segment(
        segment_id="s4",
        segment_type=SegmentType.PARAGRAPH,
        text="Enterprise Spec Title",
        level=0,
        page_no=1,
        order_index=3,
        docling_label="title",
    )
    assert should_skip_extraction(heading_seg) is True
    assert should_skip_extraction(title_seg) is True


def test_should_skip_extraction_linked_captions_and_footnotes() -> None:
    caption_seg = Segment(
        segment_id="s5",
        segment_type=SegmentType.PARAGRAPH,
        text="Figure 1: Diagram description",
        level=0,
        page_no=1,
        order_index=4,
        docling_label="caption",
        caption_of="s6",
    )
    footnote_seg = Segment(
        segment_id="s6",
        segment_type=SegmentType.PARAGRAPH,
        text="[1] Short note",
        level=0,
        page_no=1,
        order_index=5,
        docling_label="footnote",
    )
    assert should_skip_extraction(caption_seg) is True
    assert should_skip_extraction(footnote_seg) is True


def test_should_skip_extraction_micro_fragments_vs_retained() -> None:
    short_text = Segment(
        segment_id="s7",
        segment_type=SegmentType.PARAGRAPH,
        text="Draft copy",
        level=0,
        page_no=1,
        order_index=6,
        docling_label="paragraph",
    )
    assert should_skip_extraction(short_text, min_chars=50, min_words=8) is True

    dense_text = Segment(
        segment_id="s8",
        segment_type=SegmentType.PARAGRAPH,
        text="This is a substantive sentence detailing the operational rules and compliance requirements for the system.",
        level=0,
        page_no=1,
        order_index=7,
        docling_label="paragraph",
    )
    assert should_skip_extraction(dense_text, min_chars=50, min_words=8) is False


def test_should_never_skip_tables_figures_formulas_code() -> None:
    table_seg = Segment(
        segment_id="s9",
        segment_type=SegmentType.TABLE,
        text="| A | B |\n|---|---|",
        level=0,
        page_no=1,
        order_index=8,
        docling_label="table",
    )
    formula_seg = Segment(
        segment_id="s10",
        segment_type=SegmentType.PARAGRAPH,
        text="E = mc^2",
        level=0,
        page_no=1,
        order_index=9,
        docling_label="formula",
    )
    code_seg = Segment(
        segment_id="s11",
        segment_type=SegmentType.PARAGRAPH,
        text="x = 42",
        level=0,
        page_no=1,
        order_index=10,
        docling_label="code",
    )
    figure_seg = Segment(
        segment_id="s12",
        segment_type=SegmentType.FIGURE,
        text="[figure]",
        level=0,
        page_no=1,
        order_index=11,
        docling_label="picture",
    )
    assert should_skip_extraction(table_seg) is False
    assert should_skip_extraction(formula_seg) is False
    assert should_skip_extraction(code_seg) is False
    assert should_skip_extraction(figure_seg) is False


@pytest.mark.asyncio
async def test_blurb_generator_skips_low_value_segments_heuristically() -> None:
    """
    BlurbGenerator is heuristic-only (no LLM path exists on this class at
    all -- see the module docstring). should_skip_extraction() still governs
    which segments get a blurb at all: skipped segments (headings, furniture,
    micro-fragments) get "" since they never reach Graphiti; everything else
    gets a real structural blurb from generate_blurb_heuristic().
    """
    gen = BlurbGenerator()

    heading_seg = Segment(
        "s1", SegmentType.HEADING, "Section 1", 1, 1, 0, docling_label="section_header"
    )
    short_seg = Segment("s2", SegmentType.PARAGRAPH, "Draft", 0, 1, 1, docling_label="paragraph")
    dense_seg = Segment(
        "s3",
        SegmentType.PARAGRAPH,
        "This is a detailed paragraph explaining compliance policies and operational constraints in detail.",
        0,
        1,
        2,
        docling_label="paragraph",
    )

    blurbs = await gen.generate_blurbs([heading_seg, short_seg, dense_seg], "Whole document text")

    assert "s1" in blurbs
    assert "s2" in blurbs
    assert "s3" in blurbs
    # Heading and micro-fragment are skipped by should_skip_extraction()
    assert blurbs["s1"] == ""
    assert blurbs["s2"] == ""
    # The dense paragraph clears the skip thresholds and gets a real blurb
    assert blurbs["s3"] != ""


def test_real_lenovo_pdf_filtering() -> None:
    """Test skip extraction logic on the real Lenovo ThinkPad L13 Gen4 Hardware Maintenance Manual PDF."""
    from pathlib import Path

    from knowledge_engine.ingestion.parsing.parser import DoclingParser
    from knowledge_engine.ingestion.segmentation.chunker import LayoutSegmenter

    pdf_path = Path(
        "/Users/aimenmalik/development/Projects/Docs-Engine/docs/sample-docs/product_specs_manuals/Lenovo/lenovo_thinkpad_l13_gen4_hardware_maintenance_manual.pdf"
    )
    if not pdf_path.exists():
        pytest.skip("Lenovo PDF sample file not found on disk")

    parser = DoclingParser(ocr_enabled=False)
    conv = parser.parse(pdf_path)
    segmenter = LayoutSegmenter()
    segments = segmenter.segment(conv.document, doc_id="lenovo-l13")

    settings = get_settings()
    min_chars = settings.skip_extraction_min_chars
    min_words = settings.skip_extraction_min_words

    extractable = [
        s
        for s in segments
        if not should_skip_extraction(s, min_chars=min_chars, min_words=min_words)
    ]
    skipped = [
        s for s in segments if should_skip_extraction(s, min_chars=min_chars, min_words=min_words)
    ]

    assert len(segments) > 1000
    assert len(skipped) > len(extractable)  # Over 50% skipped in real manual
    assert any(s.segment_type == SegmentType.TABLE for s in extractable)
    assert any(s.docling_label == "picture" for s in extractable)
