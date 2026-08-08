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

**`redis` version:** `falkordb>=1.6.1` requires `redis>=7.1.0`. The old `redis<6.0` constraint was from an older embedded-mode driver and no longer applies to the client-mode setup we use. `redis 8.x` works fine.

**Security:** Use `graphiti-core>=0.28.2`. Earlier versions have CVE-2026-32247 (Cypher injection vulnerability).

**Docker + FalkorDB:** The official `zepai/graphiti-mcp` Docker image defaults to Neo4j and has known instability with FalkorDB env vars (open GitHub issues as of mid-2026). Run Graphiti as a local Python process (`uv run python -m knowledge_engine.mcp.server`) pointing at a standalone FalkorDB Docker container instead of using the official Graphiti image.

---

## Phase 0 — Do This First

Before building any ingestion pipeline, complete the Phase 0 spike in `eval/extraction_spike/`.
See that folder's `README.md` for instructions. The spike validates:

1. FalkorDB + Graphiti connect and exchange data correctly
2. `group_id` (region) querying works as documented
3. A GL→AGL temporal contradiction triggers correct supersession

**Do not skip this.** If something in Graphiti's behaviour doesn't hold on real data, it is far better to discover it before the full pipeline is built.
