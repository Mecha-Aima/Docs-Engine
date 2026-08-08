"""
ingestion/parsing  —  DOC-7
===========================
Docling wrapper: turns a raw file path (PDF, DOCX, XLSX, MD, HTML)
into Docling's DocumentConvertResult, which preserves layout, tables,
reading order, and image positions.

Owner: the teammate assigned to DOC-7.
Epic:  Ingestion (DOC-7 through DOC-13)

What belongs here
-----------------
- DoclingParser class (or function) that wraps DocumentConverter
- Format detection: decide which Docling pipeline options to activate
  based on the file extension or MIME type (PDF vs DOCX vs image-heavy)
- OCR toggle: Docling ships a VLM/OCR backend — expose a flag so callers
  can enable it for scanned PDFs without changing the public interface
- Return type: should output a normalised intermediate representation
  that the segmentation layer can consume regardless of input format

What does NOT belong here
--------------------------
- Chunking / splitting logic  → segmentation/
- Blurb generation            → blurbs/
- Metadata tagging            → metadata.py
- Graph ingestion calls       → pipeline.py

Key references
--------------
- Docling API: https://ds4sd.github.io/docling/
- Implementation plan §4 (Component 1 — Ingestion Pipeline)
- DOC-7 acceptance criteria in the project board
"""
