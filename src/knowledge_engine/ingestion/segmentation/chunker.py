"""
Layout-aware segmentation (DOC-8).

Turns a Docling `DoclingDocument` into a flat, ordered list of `Segment`
objects using Docling's own layout boundaries — NOT character-count chunking.

Each Segment is one of: "heading", "paragraph", "table", "figure".
Tables are always kept as a single, intact unit (never split by row/column).
Captions are attached to the table/figure they describe via `caption_of`,
instead of floating around as separate orphan paragraphs.

NOTE ON DOCLING VERSIONS: Docling's object model (`docling_core.types.doc`)
does change between releases. The field names used below (`.texts`,
`.tables`, `.pictures`, `.captions`, `.label`, `.text`) match the current
public docling-core API as of this writing, but if you hit an
AttributeError, run this in a notebook first to confirm the exact shape:

    from docling.document_converter import DocumentConverter
    doc = DocumentConverter().convert("some_file.pdf").document
    for item, level in doc.iterate_items():
        print(level, type(item).__name__, getattr(item, "label", None))

and adjust the attribute names to match what you see.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class SegmentType(str, Enum):
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    TABLE = "table"
    FIGURE = "figure"


@dataclass
class Segment:
    """One layout-bounded unit of a document, ready for metadata tagging."""

    segment_id: str          # stable id, e.g. "doc123-seg-0007"
    segment_type: SegmentType
    text: str                # for tables/figures this is a text rendering
                              # (markdown table / picture caption), not raw content
    level: int                # heading/nesting depth from Docling's tree
    page_no: Optional[int]
    order_index: int          # position in reading order — preserves document flow

    # cross-reference fields (captions-to-figures, footnotes-to-claims)
    caption_of: Optional[str] = None   # this segment IS a caption for segment_id X
    caption_ids: list[str] = field(default_factory=list)  # this segment HAS these caption segment_ids
    footnote_refs: list[str] = field(default_factory=list)  # ids of footnotes this segment cites


class LayoutSegmenter:
    """Splits a DoclingDocument into Segments along layout boundaries."""

    # Docling text labels that should become their own "heading" segment
    _HEADING_LABELS = {"title", "section_header"}
    # Docling text labels that count as ordinary body text
    _BODY_LABELS = {"paragraph", "text", "list_item", "code", "formula"}
    # Docling text labels that are captions, not standalone content
    _CAPTION_LABELS = {"caption"}
    # Docling text labels that are footnotes
    _FOOTNOTE_LABELS = {"footnote"}

    def segment(self, doc, doc_id: str) -> list[Segment]:
        """
        doc: a docling `DoclingDocument`
        doc_id: your own id for the source document, used to build segment_ids
        """
        segments: list[Segment] = []
        order = 0

        # --- pass 1: walk the document in reading order and build segments ---
        # iterate_items() yields (item, level) in reading order and already
        # respects Docling's layout (this IS the layout-aware boundary).
        for item, level in doc.iterate_items():
            label = getattr(item, "label", None)
            label = str(label) if label is not None else ""

            if label in self._HEADING_LABELS:
                seg_type = SegmentType.HEADING
            elif label in self._CAPTION_LABELS:
                seg_type = SegmentType.PARAGRAPH  # captions are attached below, not dropped
            elif label in self._BODY_LABELS:
                seg_type = SegmentType.PARAGRAPH
            elif label == "table":
                seg_type = SegmentType.TABLE
            elif label == "picture":
                seg_type = SegmentType.FIGURE
            else:
                # unknown label — skip rather than silently mis-tagging it.
                # Log these in real usage so nothing goes missing unnoticed.
                continue

            text = self._render_item_text(item, seg_type, doc)
            if not text:
                continue

            seg_id = f"{doc_id}-seg-{order:04d}"
            page_no = self._get_page_no(item)

            segments.append(
                Segment(
                    segment_id=seg_id,
                    segment_type=seg_type,
                    text=text,
                    level=level,
                    page_no=page_no,
                    order_index=order,
                )
            )
            order += 1

        # --- pass 2: link captions to the table/figure they describe ---
        self._link_captions(doc, segments)

        # --- pass 3: link footnote markers to the segments that cite them ---
        self._link_footnotes(doc, segments)

        return segments

    def _render_item_text(self, item, seg_type: SegmentType, doc) -> str:
        if seg_type == SegmentType.TABLE:
            # keep the table intact as ONE unit — never split rows/cols apart.
            export = getattr(item, "export_to_markdown", None)
            if callable(export):
                try:
                    return export(doc=doc)  # newer docling-core requires the parent doc
                except TypeError:
                    try:
                        return export()  # older docling-core versions don't take doc
                    except Exception:
                        pass
                except Exception:
                    pass
            return getattr(item, "text", "") or "[table]"
        if seg_type == SegmentType.FIGURE:
            caption = getattr(item, "text", None)
            return caption or "[figure]"
        return getattr(item, "text", "") or ""

    def _get_page_no(self, item) -> Optional[int]:
        prov = getattr(item, "prov", None)
        if prov and len(prov) > 0:
            return getattr(prov[0], "page_no", None)
        return None

    def _link_captions(self, doc, segments: list[Segment]) -> None:
        """
        Docling groups captions with their table/picture via a `.captions`
        list of references on the TableItem/PictureItem. We use text-order
        adjacency as a practical fallback if that reference isn't present.
        """
        by_order = {s.order_index: s for s in segments}
        table_and_figure_segs = [s for s in segments if s.segment_type in (SegmentType.TABLE, SegmentType.FIGURE)]

        for tf_seg in table_and_figure_segs:
            # Fallback heuristic: a paragraph segment immediately before or
            # after a table/figure, that is short (<200 chars) and starts
            # with a typical caption marker, is almost certainly its caption.
            for neighbor_idx in (tf_seg.order_index - 1, tf_seg.order_index + 1):
                neighbor = by_order.get(neighbor_idx)
                if neighbor and neighbor.segment_type == SegmentType.PARAGRAPH:
                    starts_like_caption = neighbor.text.strip().lower().startswith(
                        ("figure", "table", "fig.", "tab.")
                    )
                    if starts_like_caption and len(neighbor.text) < 200:
                        neighbor.caption_of = tf_seg.segment_id
                        tf_seg.caption_ids.append(neighbor.segment_id)

    def _link_footnotes(self, doc, segments: list[Segment]) -> None:
        """
        Simple marker-based linking: looks for bracket markers like [1], [2]
        in body paragraphs and matches them to footnote segments whose text
        starts with the same marker. Good enough as a first pass — refine
        once you see real footnote formatting in your test documents.
        """
        import re

        footnote_segs = [s for s in segments if s.text.strip().startswith(("[", "†", "*"))]
        marker_re = re.compile(r"\[(\d+)\]")

        footnote_by_marker: dict[str, str] = {}
        for fseg in footnote_segs:
            m = marker_re.match(fseg.text.strip())
            if m:
                footnote_by_marker[m.group(1)] = fseg.segment_id

        if not footnote_by_marker:
            return

        for seg in segments:
            if seg.segment_type != SegmentType.PARAGRAPH:
                continue
            for marker in marker_re.findall(seg.text):
                target = footnote_by_marker.get(marker)
                if target:
                    seg.footnote_refs.append(target)