# Knowledge Graph Mapping Changelog

## 2026-08-09

- DOC-16: Added runtime settings and Graphiti client setup for FalkorDB by default, with Neo4j fallback.
- DOC-17: Added the eight generic Pydantic entity models used by Graphiti extraction.
- DOC-18: Added the eight generic Pydantic edge models and explicit `RelatedTo` fallback.
- DOC-14/DOC-19: Added Graphiti episode kwargs mapper with region mapped to `group_id`.
- DOC-20: Added GL/AGL conflict policy helpers for supersede, dispute, and deferred review.
- DOC-21: Added YAML-backed alias registry and low-confidence merge review logging.
- DOC-22: Added JSONL schema governance log with pending review CLI.
- Epic 2 Quality & API Completion:
  - Re-exported full graph package public API in `src/knowledge_engine/graph/__init__.py`.
  - Resolved Python 3.12 `datetime.now(UTC)` deprecation warnings.
  - Verified `ruff check src tests` passes with 0 errors.
  - Verified `mypy --python-version 3.12 src` passes with 0 errors across 24 source files.
  - Verified `pytest` passes 19 unit tests with 0 test failures.
  - Tested governance CLI (`python -m knowledge_engine.graph.governance review`).

Next:

- Ready for integration with Component 1 (Ingestion pipeline) and Component 3 (Retrieval & MCP exposure).

