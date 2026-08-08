"""
Tests — Ingestion
==================
All tests for the ingestion/ track (DOC-7 through DOC-12) go in this folder.

Testing strategy
----------------
- Unit tests for each module in isolation (mock the Docling and LLM APIs)
- Integration tests that run real Docling parsing against sample fixture files
  (store small fixture PDFs and DOCX in tests/ingestion/fixtures/)
- Do NOT test against a live Graphiti/FalkorDB instance here — that's an
  integration concern for tests/graph/. Use a mock graphiti_client in
  ingestion tests.

Fixture files needed (create these as the modules are implemented)
-------------------------------------------------------------------
  fixtures/sample_gl.pdf    — a short (1–3 page) GL spec PDF
  fixtures/sample_agl.docx  — a short AGL Word document with a table
  fixtures/sample.md        — a simple markdown policy document

Suggested test files to create
-------------------------------
  test_parsing.py     — tests for parsing/__init__.py (DOC-7)
    - test_parse_pdf_returns_docling_result()
    - test_parse_docx_returns_docling_result()
    - test_scanned_pdf_triggers_ocr_backend()

  test_segmentation.py — tests for segmentation/__init__.py (DOC-8)
    - test_segments_by_heading_boundaries()
    - test_table_is_single_segment()
    - test_oversized_segment_triggers_split_warning()

  test_blurbs.py       — tests for blurbs/__init__.py (DOC-9)
    - test_blurb_is_prepended_to_segment_text()
    - test_blurb_generation_uses_document_context()
    - test_blurb_call_uses_cached_prefix() — verify prompt caching logic

  test_metadata.py     — tests for metadata.py (DOC-10)
    - test_metadata_tag_contains_required_fields()
    - test_invalid_region_raises_value_error()
    - test_invalid_lifecycle_stage_raises_value_error()
    - test_source_document_id_is_deterministic()

  test_pipeline.py     — tests for pipeline.py (DOC-11, DOC-12)
    - test_add_document_calls_all_steps_in_order()
    - test_idempotency_skips_already_ingested_document()
    - test_parse_failure_does_not_abort_batch()
"""
