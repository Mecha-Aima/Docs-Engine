"""
ingestion/segmentation  —  DOC-8
=================================
Layout-aware chunking: takes Docling's structured document output and
produces a list of Segment objects — one per logical unit (heading block,
paragraph, table, figure+caption pair).

Owner: the teammate assigned to DOC-8.
Epic:  Ingestion (DOC-7 through DOC-13)

What belongs here
-----------------
- Segment dataclass / TypedDict (id, text, type, page_range, section_path)
- LayoutSegmenter: walks Docling's element tree and splits at heading
  boundaries, table boundaries, and figure/caption pairs — NOT at
  arbitrary character counts
- Table preservation rule: a table that fits within Graphiti's ~8K-token
  episode budget should stay as one Segment; only split if it overflows
- Size-cap guard: if any Segment exceeds the configured max_tokens limit
  (see config.py), split it further and emit a warning — do not silently
  truncate

What does NOT belong here
--------------------------
- Docling parsing call  → parsing/
- Contextual blurb text → blurbs/
- Metadata fields       → metadata.py

Key references
--------------
- Graphiti chunking guidance: https://help.getzep.com/chunking-large-documents
- Implementation plan §4 (Segmentation)
- DOC-8 acceptance criteria
"""
