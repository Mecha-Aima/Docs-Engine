"""
ingestion/  —  Epic 1 (DOC-7 through DOC-13)
=============================================
The document ingestion pipeline: turns raw files into metadata-tagged
Graphiti episodes.

Module map
----------
  parsing/         — Docling wrapper; handles PDF, DOCX, XLSX, MD  (DOC-7)
  segmentation/    — layout-aware chunk splitting                   (DOC-8)
  blurbs/          — contextual blurb LLM call + prompt caching    (DOC-9)
  metadata.py      — MetadataTag dataclass + field validation       (DOC-10)
  pipeline.py      — add_document() — the public entry point       (DOC-11,12)

Data flow
---------
  add_document(file_path, region, lifecycle_stage)
       │
       ▼
  parsing.parse_document(file_path)
       │  → DoclingResult (structured doc with layout)
       ▼
  segmentation.segment(result)
       │  → list[Segment]  (heading/paragraph/table/figure units)
       ▼
  blurbs.generate_blurbs(segments, doc_context)
       │  → list[BlurbedSegment]  (blurb prepended to each segment)
       ▼
  metadata.build_metadata_tag(file_path, region, lifecycle_stage, segment)
       │  → MetadataTag  (validated, deterministic ID attached)
       ▼
  graphiti_client.add_episode(...)  ← called inside pipeline.py for each segment

Public API (what other tracks import from here)
-----------------------------------------------
  from knowledge_engine.ingestion.pipeline import add_document

Nobody else should import from ingestion/ sub-modules directly.
"""
