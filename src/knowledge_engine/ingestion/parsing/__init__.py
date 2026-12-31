"""
ingestion/parsing  —  DOC-7
===========================
Docling wrapper: turns a raw file path (PDF, DOCX, XLSX, MD, HTML etc)
into Docling's ConversionResult, which preserves layout, tables,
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
"""

from knowledge_engine.ingestion.parsing.parser import DoclingParser

__all__ = ["DoclingParser"]
