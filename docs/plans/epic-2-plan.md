# Epic 2 Knowledge Graph Mapping Layer

## Summary
Implement Epic 2 around Graphiti, using Graphiti for graph extraction, temporal edges, hybrid search, communities, and MCP base behavior, while adding only the project-specific mapping pieces described in [docs/implementation-plan.md](/Users/aimenmalik/development/Projects/Docs-Engine/docs/implementation-plan.md): ontology, episode-to-graph wiring, region partitioning, GL/AGL policy, alias resolution, governance, synthetic fixtures, and tests.

Research basis: Graphiti’s current source shows `Graphiti` accepts custom clients/drivers and `add_episode()` supports `entity_types`, `edge_types`, `edge_type_map`, `group_id`, and custom extraction instructions; entity types are Pydantic models and cannot collide with core `EntityNode` fields. The Graphiti MCP README confirms built-in MCP tools, FalkorDB/Neo4j support, built-in entity config, and provider config patterns. Sources: [Graphiti core source](https://github.com/getzep/graphiti/blob/main/graphiti_core/graphiti.py), [entity type validation](https://github.com/getzep/graphiti/blob/main/graphiti_core/utils/ontology_utils/entity_types_utils.py), [Graphiti MCP README](https://github.com/getzep/graphiti/blob/main/mcp_server/README.md).

## Execution Sequence
Use Jira Epic 2 only: `DOC-2`, with child issues `DOC-14` through `DOC-22`. For each task, transition `To Do -> In Progress` using transition `21`, `In Review` using `31` after implementation, and `Done` using `41` only after tests pass.

1. `DOC-16`: install/sync the `graph` extra, verify local `graphiti_core` API signatures, wire `get_settings()` and `get_graphiti_client()` in [config.py](/Users/aimenmalik/development/Projects/Docs-Engine/src/knowledge_engine/config.py), defaulting to FalkorDB via `graph_driver` and keeping Neo4j fallback.
2. Add `docs/sample-docs/` to [.gitignore](/Users/aimenmalik/development/Projects/Docs-Engine/.gitignore) before any commits so sample PDFs/spreadsheets stay local.
3. Create [src/knowledge_engine/graph/CHANGELOG.md](/Users/aimenmalik/development/Projects/Docs-Engine/src/knowledge_engine/graph/CHANGELOG.md) and update it after each completed Epic 2 task with date, Jira key, changed behavior, tests run, and next issue.
4. `DOC-17`, `DOC-18`, `DOC-14`: define the ontology and exported Graphiti config helpers.
5. `DOC-19`, `DOC-20`: wire episode mapping, region `group_id`, and GL/AGL temporal policy.
6. `DOC-21`, `DOC-22`: add alias resolution and schema governance.
7. Add synthetic graph fixtures and tests so Epic 2 can be developed before Epic 1 ingestion is complete.

## Key Changes
Implement entity models in [entities.py](/Users/aimenmalik/development/Projects/Docs-Engine/src/knowledge_engine/graph/schema/entities.py) as Pydantic `BaseModel`s: `Organization`, `Product`, `Capability`, `Process`, `Requirement`, `Policy`, `Document`, `Event`. Keep fields optional and vertical-agnostic: `description`, `subtype`, date/status fields where relevant, and `lifecycle_stage`/`region` only on document/event-style models. Do not define `name`, `uuid`, `group_id`, `labels`, `created_at`, `summary`, `attributes`, or `name_embedding`.

Implement edge models in [edges.py](/Users/aimenmalik/development/Projects/Docs-Engine/src/knowledge_engine/graph/schema/edges.py) as Pydantic `BaseModel`s: `PartOf`, `Implements`, `DependsOn`, `GovernedBy`, `OwnedBy`, `Supersedes`, `MentionedIn`, `RelatedTo`. Include attributes such as `reason`, `confidence`, `evidence`, `disputed`, and `source_document_id` where useful, but keep extraction guidance in docstrings/`Field(description=...)`.

Expose stable helpers from `graph/schema/__init__.py`:
`ENTITY_TYPES`, `EDGE_TYPES`, `EDGE_TYPE_MAP`, `get_entity_types()`, `get_edge_types()`, and `get_edge_type_map()`. `EDGE_TYPE_MAP` must include explicit pairs for common cases and an `("Entity", "Entity"): ["RelatedTo"]` fallback.

Add a mapping adapter, either in `graph/__init__.py` or a new `graph/mapper.py`, with:
`build_episode_kwargs(segment, metadata, body, reference_time) -> dict`
returning Graphiti-ready kwargs: `name`, `episode_body`, `source=EpisodeType.text`, `source_description`, `reference_time`, `group_id=metadata.region`, `entity_types`, `edge_types`, `edge_type_map`, and custom extraction instructions emphasizing provenance and domain-agnostic extraction.

Implement `ConflictPolicy` behavior in [temporal.py](/Users/aimenmalik/development/Projects/Docs-Engine/src/knowledge_engine/graph/temporal.py). Default is `DISPUTE`: preserve Graphiti’s invalidation behavior, then mark the superseded GL edge as `disputed=True` and keep source provenance visible. If Graphiti exposes invalidated edges in `AddEpisodeResults`, use those; otherwise implement a small post-ingestion query adapter that can be mocked in tests and later bound to driver queries.

Implement [resolution.py](/Users/aimenmalik/development/Projects/Docs-Engine/src/knowledge_engine/graph/resolution.py) with `AliasRegistry` backed by [aliases.yaml](/Users/aimenmalik/development/Projects/Docs-Engine/src/knowledge_engine/graph/aliases.yaml). Normalize aliases case-insensitively, return canonical names before semantic matching, and log low-confidence unresolved merge candidates to `eval/merge_review_queue.jsonl`.

Implement [governance.py](/Users/aimenmalik/development/Projects/Docs-Engine/src/knowledge_engine/graph/governance.py) as a JSONL-backed `TypeReviewLog` at `eval/governance_log.jsonl`, with deduplication by `(type_kind, proposed_name)`, frequency increments, pending listing, approve/reject/alias actions, and a minimal CLI: `python -m knowledge_engine.graph.governance review`.

## Synthetic Data
Add small, committed synthetic fixtures under `tests/fixtures/graph/`, not under `docs/sample-docs/`. Include at least:
`au_gl_obstacle_detection.json`, `au_agl_obstacle_detection_update.json`, `my_gl_no_obstacle_feature.json`, and `uk_policy_governance.json`.

Each fixture should represent already-structured ingestion output: segment text, contextual blurb, metadata, expected entities, expected edges, region, lifecycle stage, section/page, and reference date. Use these for deterministic unit tests without Docling, real PDFs, or live LLM calls.

## Test Plan
Add unit tests for schema exports: all 8 entity types and 8 edge types exist, are Pydantic models, have no protected field names, and `RelatedTo` remains in the fallback edge map.

Add mapper tests with fake metadata/segments: `group_id` equals region, `reference_time` uses document date, source description includes filename/region/lifecycle/section, and Graphiti kwargs include schema maps.

Add temporal tests with fake edge objects/results: `DISPUTE` marks superseded GL facts disputed, `SUPERSEDE` leaves Graphiti default behavior untouched, and `DEFER` records a review item without promoting a conflict.

Add resolution/governance tests: aliases resolve deterministically, unknown aliases return `None`, low-confidence candidates are logged, proposed type logging deduplicates and increments frequency, and approve/reject/alias status transitions persist.

Run, in order: `uv sync --extra graph --group dev`, `uv run pytest tests/graph`, `uv run pytest tests`, `uv run ruff check src tests`, and `uv run mypy src`. If dependency sync requires network access, request approval before running it.

## Assumptions
Epic 2 scope stops at the mapping layer plus synthetic mapping tests. Retrieval/MCP files may be touched only if needed to prove graph outputs are shaped correctly, but full `DOC-24` through `DOC-31` remains outside this Epic 2 implementation.

FalkorDB remains the default backend per repo config and the implementation plan; Neo4j support is kept as a fallback path.

GL/AGL support is implemented as generic lifecycle metadata and conflict policy, but tests use synthetic GL/AGL fixtures because the current sample documents are not reliably GL/AGL.

No real sample documents from `docs/sample-docs/` are committed. Only small synthetic fixtures under `tests/fixtures/graph/` are committed.
