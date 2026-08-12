# MCP Server Expansion Plan: Enterprise RAG Capabilities

**Status:** Planned (Post-Merge Task)  
**Target Branch:** `feature/mcp` / `feature/retrieval`  
**Prerequisite:** Complete merge of `feature/mcp` with `feature/retrieval`  

---

## 1. Executive Summary

This document outlines the expansion plan for the `knowledge-engine` MCP server following the merge of `feature/mcp` into `feature/retrieval`.

While the current MCP implementation exposes primitive graph search and single-chunk ingestion tools, transforming the server into a complete, general-purpose **Enterprise Graph RAG Engine** requires expanding the tool surface. The planned tools will enable AI agents to perform full document intake, deep $N$-hop graph traversal, cross-document comparison, global topic discovery, and temporal revision auditing across diverse enterprise document sets (e.g. specifications, contracts, financial reports, manuals, and policies).

---

## 2. Current vs. Planned Tool Surface

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                         MCP SERVER TOOL EVOLUTION                            │
├──────────────────────────────────────────────────────────────────────────────┤
│ CURRENT PRIMITIVE TOOLS (7)                                                  │
│ - search_facts         : Hybrid BM25 + Vector + Graph search over facts      │
│ - search_entities      : Search entity nodes                                   │
│ - get_entity           : Lookup single entity & attached facts by UUID       │
│ - list_episodes        : Audit ingested episodes per region graph            │
│ - add_episode          : Ingest single pre-extracted text chunk              │
│ - delete_episode       : Retract single episode by UUID                      │
│ - graph_status         : System & database health probe                      │
├──────────────────────────────────────────────────────────────────────────────┤
│ PLANNED ENTERPRISE RAG EXTENSIONS (8)                                        │
│ 1. ingest_document     : Full doc intake (PDF/DOCX/XLSX -> Docling -> Graph) │
│ 2. delete_document     : Retract entire document and all derived episodes    │
│ 3. get_ingestion_status: Check document processing & idempotency state      │
│ 4. get_entity_subgraph : N-hop graph neighborhood expansion                  │
│ 5. multi_query_search  : HyDE / Query decomposition for multi-faceted QA     │
│ 6. compare_documents   : Compare facts/statements between Document A & B     │
│ 7. explore_topics      : High-level topic map via Graphiti Leiden clusters    │
│ 8. trace_fact_history  : Audit temporal evolution of facts across revisions   │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Detailed Specifications of Planned Tools

### Layer 1: Document Intake & Processing Ops

#### 3.1 `ingest_document`
* **Purpose:** Allows an agent to submit a local file path (PDF, DOCX, XLSX, Markdown) for full layout-aware parsing and graph ingestion.
* **Under the Hood:** Calls `add_document()` from `src/knowledge_engine/ingestion/pipeline.py`.
  1. Parses document using `DoclingParser`.
  2. Segments layout using `LayoutSegmenter`.
  3. Generates contextual blurbs per segment via `BlurbGenerator`.
  4. Tags structured metadata (`source_document_id`, `region`, `lifecycle_stage`, `page_numbers`).
  5. Submits resulting episodes to `Graphiti`.
* **Inputs:**
  * `file_path` (`str`, required): Absolute or relative path to the document file.
  * `region` (`str`, optional): Region/group_id partition code (defaults to `"GLOBAL"`).
  * `lifecycle_stage` (`str`, optional): Lifecycle stage tag (defaults to `"GL"`).
  * `force` (`bool`, optional): Re-ingest even if file hash matches cache.
* **Outputs:** `{ source_document_id: str, episodes_created: int, entities_extracted: int, facts_extracted: int, error: ToolError | None }`

#### 3.2 `delete_document`
* **Purpose:** Retracts an entire document from the knowledge graph.
* **Under the Hood:** Looks up all episode UUIDs tagged with `source_document_id` or `source_filename` and calls `graphiti.remove_episode(uuid)` for each, preserving shared entity nodes supported by other active documents.
* **Inputs:** `source_document_id` (`str`, required) or `source_filename` (`str`).
* **Outputs:** `{ source_document_id: str, episodes_deleted: int, error: ToolError | None }`

#### 3.3 `get_ingestion_status`
* **Purpose:** Checks whether a document has already been processed into the graph (idempotency status check).
* **Inputs:** `file_path` (`str`) or `file_hash` (`str`).
* **Outputs:** `{ ingested: bool, source_document_id: str | None, episode_count: int, ingestion_timestamp: str | None, error: ToolError | None }`

---

### Layer 2: Graph Traversal & Deep Reasoning

#### 3.4 `get_entity_subgraph`
* **Purpose:** Extracts an $N$-hop neighborhood subgraph around central entities to help agents reason over connected concepts, policies, systems, or entities.
* **Under the Hood:** Traverses Graphiti entity edges outbound and inbound up to `depth` hops (default `1`, max `3`), returning connected entity nodes, edge relationships, and source citations.
* **Inputs:**
  * `uuid` (`str`, required): Central entity node UUID.
  * `depth` (`int`, default `1`): Traversal depth ($1$ or $2$ hops).
  * `region` (`str | null`): Region graph partition to target.
  * `include_superseded` (`bool`, default `false`): Include historic invalidated edges.
* **Outputs:** `{ center_entity: EntityResult, connected_entities: EntityResult[], edges: FactResult[], error: ToolError | None }`

#### 3.5 `multi_query_search`
* **Purpose:** Handles complex, multi-faceted enterprise questions by generating query variations or a hypothetical document (HyDE) prior to search.
* **Under the Hood:** Generates 3–5 search query variations using the configured LLM, executes parallel hybrid searches across all variations, and merges results using Reciprocal Rank Fusion (RRF).
* **Inputs:** `query` (`str`, required), `group_ids` (`str[] | null`), `limit` (`int`).
* **Outputs:** `{ original_query: str, expanded_queries: str[], results: FactResult[], error: ToolError | None }`

---

### Layer 3: Synthesis & Cross-Source Analytics

#### 3.6 `compare_documents`
* **Purpose:** Compares facts, policies, or specifications extracted from Document A versus Document B regarding a specific concept or topic.
* **Under the Hood:** Executes hybrid search across `doc_a_id` and `doc_b_id`, matches overlapping entities, and isolates conflicting or unique relationship edges.
* **Inputs:**
  * `doc_a_id` (`str`, required): First document ID or filename.
  * `doc_b_id` (`str`, required): Second document ID or filename.
  * `topic` (`str | null`): Specific topic or concept to narrow comparison.
* **Outputs:** `{ topic: str | None, doc_a_facts: FactResult[], doc_b_facts: FactResult[], common_entities: EntityResult[], diff_summary: str | None, error: ToolError | None }`

#### 3.7 `explore_topics` (Community Clusters)
* **Purpose:** Surfaces high-level semantic topic clusters across the knowledge graph for broad exploratory queries.
* **Under the Hood:** Queries Graphiti's Leiden community detection clusters (`graphiti.build_communities()`), returning cluster titles, member entities, and generated domain summaries.
* **Inputs:** `group_ids` (`str[] | null`), `limit` (`int`, default `10`).
* **Outputs:** `{ communities: [{ community_id: str, name: str, summary: str, entity_count: int }], error: ToolError | None }`

---

### Layer 4: Audit & Revision Control

#### 3.8 `trace_fact_history`
* **Purpose:** Audits the temporal evolution of a relationship or fact across document revisions over time.
* **Under the Hood:** Queries Graphiti edges including closed validity ranges (`valid_at` to `invalid_at`), building a chronological timeline of active, updated, and superseded facts.
* **Inputs:** `entity_uuid` (`str`, required), `relationship_name` (`str | null`).
* **Outputs:** `{ entity_uuid: str, history: [{ fact: str, valid_at: str, invalid_at: str | None, is_current: bool, provenance: ProvenanceEnvelope }], error: ToolError | None }`

---

## 4. Architecture & Implementation Sequence

Following the merge of `feature/mcp` into `feature/retrieval`, implementation will proceed in four phases:

```
Phase 1: Merge & Verification
└─ Merge feature/mcp into feature/retrieval
└─ Verify existing 52 MCP unit tests pass

Phase 2: Ingestion & Document Tools
└─ Add contract models in contract.py for ingest_document, delete_document, get_ingestion_status
└─ Implement handlers in handlers.py wrapping ingestion/pipeline.py
└─ Register tools in server.py

Phase 3: Graph Traversal & Reasoning Tools
└─ Implement get_entity_subgraph, multi_query_search, and compare_documents handlers

Phase 4: Topic Discovery & Temporal Audit Tools
└─ Implement explore_topics (Leiden communities) and trace_fact_history handlers
└─ Update docs/mcp-tool-contract.md and unit tests in tests/mcp/
```
