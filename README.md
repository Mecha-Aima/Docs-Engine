# Knowledge Engine

Multi-region enterprise knowledge engine built on [Graphiti](https://github.com/getzep/graphiti) + [Docling](https://github.com/DS4SD/docling), exposing a cross-region knowledge graph through an [MCP](https://modelcontextprotocol.io/) server.

See [`docs/implementation-plan.md`](docs/implementation-plan.md) for the full architecture and rationale.

---

## Project Structure

```
Docs-Engine/
├── src/knowledge_engine/
│   ├── ingestion/          # Epic 1: document parsing → episodes   (DOC-7–13)
│   │   ├── parsing/        # Docling wrapper                       (DOC-7)
│   │   ├── segmentation/   # layout-aware chunking                 (DOC-8)
│   │   ├── blurbs/         # contextual blurb generation           (DOC-9)
│   │   ├── metadata.py     # MetadataTag dataclass + validation     (DOC-10)
│   │   └── pipeline.py     # add_document() orchestrator           (DOC-11,12)
│   │
│   ├── graph/              # Epic 2: entity/edge schema + graph ops (DOC-14–22)
│   │   ├── schema/         # entity types, edge types               (DOC-17,18)
│   │   ├── temporal.py     # GL/AGL conflict policy                 (DOC-20)
│   │   ├── resolution.py   # cross-region entity resolution         (DOC-21)
│   │   └── governance.py   # new-type review log                    (DOC-22)
│   │
│   ├── retrieval/          # Epic 3: hybrid search configuration    (DOC-23–28)
│   │   ├── search.py       # KnowledgeSearcher wrapper              (DOC-24)
│   │   ├── tuning/         # lexical/semantic weight config         (DOC-25)
│   │   └── traversal.py    # bounded hop-limit logic                (DOC-26)
│   │
│   ├── mcp/                # Epic 4: MCP server + custom tools      (DOC-29–34)
│   │   ├── server.py       # extends Graphiti's MCP server          (DOC-30)
│   │   └── tools/
│   │       └── check_feature_exists.py                            # (DOC-31)
│   │
│   └── config.py           # shared: LLM + graph DB clients        (DOC-16,32)
│
├── tests/                  # Unit + integration tests per track
├── eval/                   # Human-evaluated retrieval quality + Phase 0 spike
├── infra/                  # Docker Compose + .env.example
└── docs/                   # Architecture documents
```

---

## Quick Start

### Prerequisites
- Python 3.11
- [uv](https://docs.astral.sh/uv/) package manager
- [Docker](https://www.docker.com/) (for FalkorDB)

### 1. Clone and install

```bash
git clone <repo-url>
cd Docs-Engine

# Install all dependencies (for full-stack development)
uv sync --all-extras

# Or install only your track's dependencies:
uv sync --extra ingestion          # if working on parsing/segmentation/blurbs
uv sync --extra graph              # if working on schema/temporal/resolution
uv sync --extra mcp --extra graph  # if working on the MCP server
```

### 2. Configure environment

```bash
cp infra/.env.example .env
# Edit .env with your LLM API key and graph DB settings
```

### 3. Start the graph database

```bash
docker compose -f infra/docker-compose.yml up -d falkordb
```

### 4. Run tests

```bash
uv run pytest tests/ -v
```

---

## Track Ownership

| Epic | Folder | Tickets | Owner |
|------|--------|---------|-------|
| Ingestion | `src/knowledge_engine/ingestion/` | DOC-7 to DOC-13 | |
| Graph/Mapping | `src/knowledge_engine/graph/` | DOC-14 to DOC-22 | |
| Retrieval | `src/knowledge_engine/retrieval/` | DOC-23 to DOC-28 | |
| MCP/Deployment | `src/knowledge_engine/mcp/` | DOC-29 to DOC-34 | |

**Shared file:** `src/knowledge_engine/config.py` is owned jointly by DOC-16 and DOC-32.
Coordinate changes there — it is the highest merge-conflict risk in the whole repo.

---

## Dependency Notes

> The following notes are important for avoiding wasted setup time.

**Python version:** 3.11 (both `graphiti-core` and `docling` require ≥3.10; 3.11 avoids 3.12 ML-dep issues).

**`graphiti-core[falkordb]` + `neo4j`:** Installing both is safe — no version conflict. The `neo4j` driver is a hard dep of `graphiti-core` base regardless of which backend you use; `falkordb` uses a different socket protocol.

**`redis` version:** must be `>=8.0.0,<8.1.0`. The upper bound is load-bearing, not
caution: `redis 8.1.0` and `falkordb 1.6.2` cannot open a connection at all
(`TypeError: Redis.__init__() got an unexpected keyword argument 'himport_registry'`).
Found during the Phase 0 spike — see [`eval/extraction_spike/spike_results.md`](eval/extraction_spike/spike_results.md)
for the diagnosis.

**Security:** Use `graphiti-core>=0.28.2`. Earlier versions have CVE-2026-32247 (Cypher injection vulnerability).

**Docker + FalkorDB:** The official `zepai/graphiti-mcp` Docker image defaults to Neo4j and has known instability with FalkorDB env vars (open GitHub issues as of mid-2026). Run Graphiti as a local Python process (`uv run python -m knowledge_engine.mcp.server`) pointing at a standalone FalkorDB Docker container instead of using the official Graphiti image.

**Graphiti's MCP server is not importable.** It is not in the `graphiti-core` PyPI package
— it ships as a standalone app in their GitHub repo. `knowledge_engine.mcp.server` builds
the equivalent tool surface directly on `graphiti-core`; see
[`docs/mcp-tool-contract.md`](docs/mcp-tool-contract.md) §"Not implemented" and
`mcp/server.py` for why.

**Regions are separate graphs on FalkorDB.** A Graphiti `group_id` is not a property
filter — it is a distinct FalkorDB graph, and `group_ids=None` searches only one of them.
Anything querying the graph directly must account for this; `mcp/handlers.py` already does.
Details in the spike results.

---

## Phase 0 — Done (read the results before building on the graph)

The Phase 0 spike has been run. **Verdict: proceed with Graphiti**, with four corrections
to the implementation plan's assumptions — two of which would otherwise have produced
silently wrong answers rather than errors.

Read [`eval/extraction_spike/spike_results.md`](eval/extraction_spike/spike_results.md)
before writing code against the graph. Re-run it any time:

```bash
docker compose -f infra/docker-compose.yml up -d falkordb

uv run python eval/extraction_spike/spike.py --mode offline --clear   # no API key, no cost
uv run python eval/extraction_spike/spike.py --mode live --clear      # real extraction
```

Offline mode currently passes 18/18 checks. Extraction quality and Graphiti's *automatic*
temporal invalidation still need one live run with an `LLM_API_KEY` — see "What is still
open" in the results.

## MCP Server

```bash
uv run python -m knowledge_engine.mcp.server        # stdio
```

Seven tools: `search_facts`, `search_entities`, `get_entity`, `list_episodes`,
`add_episode`, `delete_episode`, `graph_status`. Every fact comes back with its source
document, region, and lifecycle stage. Full contract in
[`docs/mcp-tool-contract.md`](docs/mcp-tool-contract.md).
