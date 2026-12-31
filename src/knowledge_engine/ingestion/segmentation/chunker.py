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
from typing import Any, cast


class SegmentType(str, Enum):  # noqa: UP042 -- keeps str() output unchanged
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    TABLE = "table"
    FIGURE = "figure"


@dataclass
class Segment:
    """One layout-bounded unit of a document, ready for metadata tagging."""

    segment_id: str  # stable id, e.g. "doc123-seg-0007"
    segment_type: SegmentType
    text: str  # for tables/figures this is a text rendering
    # (markdown table / picture caption), not raw content
    level: int  # heading/nesting depth from Docling's tree
    page_no: int | None
    order_index: int  # position in reading order — preserves document flow

    # cross-reference fields (captions-to-figures, footnotes-to-claims)
    caption_of: str | None = None  # this segment IS a caption for segment_id X
    caption_ids: list[str] = field(
        default_factory=list
    )  # this segment HAS these caption segment_ids
    footnote_refs: list[str] = field(default_factory=list)  # ids of footnotes this segment cites
    docling_label: str | None = (
        None  # raw item label from Docling (e.g. "title", "page_header", "formula", "code")
    )

    # internal: the source Docling item this segment was built from (used for
    # native caption resolution). Not part of the public API / equality.
    _source_item: object = field(default=None, repr=False, compare=False)


def should_skip_extraction(
    segment: Segment,
    min_chars: int = 50,
    min_words: int = 8,
) -> bool:
    """Determine whether a segment is low-value and should skip LLM extraction & Graphiti episode submission.

    Rules:
    1. Skip furniture / headers / footers (page_header, page_footer, header, footer, furniture).
    2. Skip headings & titles (title, section_header, SegmentType.HEADING).
    3. Skip linked captions (caption_of is not None).
    4. Skip short footnotes (footnote label with < 30 chars).
    5. Skip micro-fragments / whitespace paragraphs (< min_chars or < min_words),
       UNLESS docling_label/segment_type is table, picture/figure, formula, or code.
    """
    label = (segment.docling_label or "").lower()

    # Rule 1: Page headers, footers, and furniture
    if label in {"page_header", "page_footer", "header", "footer", "furniture"}:
        return True

    # Rule 2: Headings and section titles
    if segment.segment_type == SegmentType.HEADING or label in {"title", "section_header"}:
        return True

    # Rule 3: Captions attached to tables/figures
    if segment.caption_of is not None:
        return True

    clean_text = segment.text.strip()
    if not clean_text:
        return True

    # Rule 4: Short footnotes
    if label == "footnote" and len(clean_text) < 30:
        return True

    # High-value structured types that should never be skipped based on length alone
    if segment.segment_type in (SegmentType.TABLE, SegmentType.FIGURE) or label in {
        "table",
        "picture",
        "formula",
        "code",
    }:
        return False

    # Rule 5: Micro-fragments / low-density text
    return len(clean_text) < min_chars and len(clean_text.split()) < min_words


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

    def segment(self, doc: Any, doc_id: str) -> list[Segment]:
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
                    docling_label=label,
                    _source_item=item,
                )
            )
            order += 1

        # --- pass 2: link captions to the table/figure they describe ---
        self._link_captions(doc, segments)

        # --- pass 2.5: merge Markdown-fragmented paragraphs (DOC-8 refinement) ---
        # Docling's Markdown backend can split one logical sentence into several
        # TextItems (one per inline-format run). Recombine them conservatively.
        segments = self._merge_fragmented_paragraphs(segments)

        # --- pass 2.6: merge short list-item labels into their sub-details ---
        # A pattern like "- Session 1: Closed Session (Part 1)" followed by a
        # nested "- Duration: 15 minutes" / "- Attendees: ..." sub-list is two
        # segments at DIFFERENT levels, so pass 2.5 above (same-level only)
        # correctly leaves them separate. If the label segment is short, it
        # gets dropped entirely by should_skip_extraction() downstream --
        # taking with it the only signal that the detail segment is "about
        # Session 1" specifically. See LayoutSegmenter._merge_short_list_item_headers.
        segments = self._merge_short_list_item_headers(segments)

        # --- pass 3: link footnote markers to the segments that cite them ---
        self._link_footnotes(doc, segments)

        return segments

    def _render_item_text(self, item: Any, seg_type: SegmentType, doc: Any) -> str:
        if seg_type == SegmentType.TABLE:
            # keep the table intact as ONE unit — never split rows/cols apart.
            export = getattr(item, "export_to_markdown", None)
            if callable(export):
                try:
                    return cast(str, export(doc=doc))  # newer docling-core requires the parent doc
                except TypeError:
                    try:
                        return cast(str, export())  # older docling-core versions don't take doc
                    except Exception:
                        pass
                except Exception:
                    pass
            return getattr(item, "text", "") or "[table]"
        if seg_type == SegmentType.FIGURE:
            caption = getattr(item, "text", None)
            return caption or "[figure]"
        return getattr(item, "text", "") or ""

    def _get_page_no(self, item: Any) -> int | None:
        prov = getattr(item, "prov", None)
        if prov and len(prov) > 0:
            return getattr(prov[0], "page_no", None)
        return None

    def _link_captions(self, doc: Any, segments: list[Segment]) -> None:
        """
        Link captions to the table/figure they describe.

        Uses O(1) pre-built dictionary lookups instead of repeated O(N) full-doc iterations.
        """
        by_order = {s.order_index: s for s in segments}
        table_and_figure_segs = [
            s for s in segments if s.segment_type in (SegmentType.TABLE, SegmentType.FIGURE)
        ]
        if not table_and_figure_segs:
            return

        # Pre-build O(1) lookups to avoid O(N^2) iterations over iterate_items() and segments
        item_by_id = {}
        for item, _level in doc.iterate_items():
            item_id = getattr(item, "id", None) or getattr(item, "uuid", None)
            if item_id:
                item_by_id[item_id] = item

        seg_by_source_id = {
            id(seg._source_item): seg for seg in segments if seg._source_item is not None
        }

        for tf_seg in table_and_figure_segs:
            # --- mechanism 1: Docling's native .captions reference list ---
            if self._link_native_captions(doc, tf_seg, segments, item_by_id, seg_by_source_id):
                continue  # native captions found; don't fall back to adjacency

            # --- mechanism 2: text-adjacency fallback ---
            for neighbor_idx in (tf_seg.order_index - 1, tf_seg.order_index + 1):
                neighbor = by_order.get(neighbor_idx)
                if neighbor and neighbor.segment_type == SegmentType.PARAGRAPH:
                    starts_like_caption = (
                        neighbor.text.strip()
                        .lower()
                        .startswith(
                            (
                                "figure",
                                "table",
                                "fig.",
                                "tab.",
                                "exhibit",
                                "chart",
                                "source:",
                                "note:",
                            )
                        )
                    )
                    if starts_like_caption and len(neighbor.text) < 300:
                        neighbor.caption_of = tf_seg.segment_id
                        tf_seg.caption_ids.append(neighbor.segment_id)

    def _link_native_captions(
        self,
        doc: Any,
        tf_seg: Segment,
        segments: list[Segment],
        item_by_id: dict[str, Any],
        seg_by_source_id: dict[int, Segment],
    ) -> bool:
        """Try Docling's native `.captions` reference list. Returns True if any linked."""
        source_item = getattr(tf_seg, "_source_item", None)
        if source_item is None:
            return False
        captions = getattr(source_item, "captions", None)
        if not captions:
            return False

        linked = False
        for cap_ref in captions:
            cap_item = self._resolve_caption_item(doc, cap_ref, item_by_id)
            if cap_item is None:
                continue
            cap_seg = seg_by_source_id.get(id(cap_item))
            if cap_seg is not None:
                cap_seg.caption_of = tf_seg.segment_id
                tf_seg.caption_ids.append(cap_seg.segment_id)
                linked = True
        return linked

    def _resolve_caption_item(self, doc: Any, cap_ref: Any, item_by_id: dict[str, Any]) -> Any:
        """Resolve a caption reference to the underlying TextItem in O(1) time."""
        if hasattr(cap_ref, "text"):
            return cap_ref
        cref = getattr(cap_ref, "cref", None)
        if cref is not None:
            return item_by_id.get(cref)
        return None

    def _merge_fragmented_paragraphs(self, segments: list[Segment]) -> list[Segment]:
        """
        Merge consecutive PARAGRAPH segments that Docling's Markdown backend
        fragmented into separate TextItems (one per inline-format run: bold,
        hyperlink, etc.).

        Conservative: only merges when there is no structural boundary (same
        level), neither segment is a caption, and the previous segment is short
        and does not end with sentence-ending punctuation — so real paragraph
        and section boundaries are preserved.
        """
        if not segments:
            return segments

        merged: list[Segment] = []
        for seg in segments:
            if (
                merged
                and seg.segment_type == SegmentType.PARAGRAPH
                and merged[-1].segment_type == SegmentType.PARAGRAPH
                and seg.level == merged[-1].level
                and merged[-1].caption_of is None
                and seg.caption_of is None
                and len(merged[-1].text) < 200
                and not self._ends_sentence(merged[-1].text)
            ):
                merged[-1].text = f"{merged[-1].text} {seg.text}".strip()
            else:
                merged.append(seg)

        # re-assign order_index after merging so reading order stays contiguous
        for i, seg in enumerate(merged):
            seg.order_index = i
        return merged

    def _merge_short_list_item_headers(self, segments: list[Segment]) -> list[Segment]:
        """
        Merge a short list-item that functions as an inline label (e.g.
        "Session 1: Closed Session (Part 1)") into the deeper-nested
        list-item segment that immediately follows it (e.g. "Duration: 15
        minutes Attendees: GitLab Board of Directors").

        Docling represents a labeled list item's own sub-bullets as separate
        segments one or more levels deeper. should_skip_extraction() drops
        short segments on length alone, and a list-item label isn't tagged
        SegmentType.HEADING, so it isn't carried forward as section context
        either -- a short label gets silently dropped, taking with it the
        only signal that the following detail segment is about it
        specifically. Extraction then sees the detail in isolation and
        correctly declines to guess what it's attached to, rather than
        fabricating an attribution -- so the fix belongs here, not in
        extraction or retrieval.

        Narrowly scoped: only merges a genuinely short (<80 char) list_item
        into an immediately-following, strictly-deeper-level segment. True
        HEADING-type segments are untouched -- they're already carried as
        section context via current_heading elsewhere in the pipeline.
        """
        if not segments:
            return segments

        merged: list[Segment] = []
        i = 0
        while i < len(segments):
            seg = segments[i]
            nxt = segments[i + 1] if i + 1 < len(segments) else None
            if (
                nxt is not None
                and seg.segment_type == SegmentType.PARAGRAPH
                and seg.docling_label == "list_item"
                and nxt.level > seg.level
                and seg.caption_of is None
                and nxt.caption_of is None
                and len(seg.text.strip()) < 80
            ):
                nxt.text = f"{seg.text.strip()} - {nxt.text.strip()}".strip()
                i += 1  # drop seg; nxt now carries seg's identifying text
                continue
            merged.append(seg)
            i += 1

        for idx, seg in enumerate(merged):
            seg.order_index = idx
        return merged

    @staticmethod
    def _ends_sentence(text: str) -> bool:
        t = text.rstrip()
        if t.endswith("..."):  # ellipsis = continuation, not a sentence end
            return False
        return t.endswith((".", "!", "?", ":", ";"))

    def _link_footnotes(self, doc: Any, segments: list[Segment]) -> None:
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
