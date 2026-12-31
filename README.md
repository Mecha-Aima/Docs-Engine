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
cp .env.example .env
# Edit .env with your LLM API key and graph DB settings
```

For LM Studio, set `LLM_PROVIDER=lmstudio` and `LLM_STRUCTURED_OUTPUT_MODE=json_schema` so Graphiti asks the local OpenAI-compatible endpoint for schema-enforced JSON, which is the mode LM Studio accepts. See "Running Fully Local (LM Studio)" below for the full local-model setup — which models to load, and two non-obvious gotchas that cost real debugging time.

### 3. Start the graph database

```bash
docker compose -f infra/docker-compose.yml up -d falkordb
```

### 4. Run tests

```bash
uv run pytest tests/ -v
```

### 5. Run the demo

A small web app ingests a document, shows the extracted graph and answers questions over it. With an API key set in `.env`:

```bash
uv sync --extra graph --extra demo
uv run python demo/app.py   # http://localhost:5000
```

See [`demo/README.md`](demo/README.md) for details.

---

## Running Fully Local (LM Studio)

The pipeline can run entirely offline against [LM Studio](https://lmstudio.ai/)'s local
OpenAI-compatible server instead of a paid API — useful once cloud rate limits become the
bottleneck, or for demoing without a network dependency.

### Model choice (tested and verified working)

| Purpose | Model | Notes |
|---|---|---|
| LLM (extraction, blurbs) | `qwen2.5-7b-instruct-1m` (Q4_K_M) | Non-reasoning instruct model. Reliable structured JSON output — see gotcha #1 below for why that matters more than raw model size. |
| Embeddings | `text-embedding-nomic-embed-text-v1.5` | **Not** `jina-embeddings-v3` — see gotcha #2. Outputs 768-dim vectors (`EMBEDDING_DIM=768`). |

Load both before starting the pipeline:

```bash
lms load qwen2.5-7b-instruct-1m --gpu max
lms load text-embedding-nomic-embed-text-v1.5
```

`.env` (see `infra/.env.example` for the full block):

```bash
LLM_PROVIDER=lmstudio
LLM_BASE_URL=http://localhost:1234/v1
LLM_MODEL=qwen2.5-7b-instruct-1m
LLM_STRUCTURED_OUTPUT_MODE=json_schema
LLM_API_KEY=lm-studio

EMBEDDING_PROVIDER=openai
EMBEDDING_BASE_URL=http://localhost:1234/v1
EMBEDDING_MODEL=text-embedding-nomic-embed-text-v1.5
EMBEDDING_API_KEY=lm-studio
EMBEDDING_DIM=768
```

### Gotcha #1 — reasoning/"thinking" models silently break extraction

Some local models (e.g. LFM2.5) emit a hidden chain-of-thought into a `reasoning_content`
field before ever writing to `content`. A modest `max_tokens` budget gets consumed
entirely by that reasoning pass, so extraction calls come back with an empty `content` and
`finish_reason == "length"` even though the model is "working correctly." Use a
non-reasoning instruct model (like `qwen2.5-7b-instruct-1m`) to avoid this class of bug
outright rather than trying to out-budget it.

### Gotcha #2 — not every "embedding" GGUF is usable via `/v1/embeddings`

Two independently-converted `jina-embeddings-v3` GGUFs (from `second-state` and `gaianet`)
both get classified by LM Studio's current runtime as `LLM` rather than `EMBEDDING`
(confirmed via `lms ls`) — the `jina-bert-v3` architecture isn't recognized as
embedding-capable by this runtime. `/v1/embeddings` returns `"No models loaded"` for
either one specifically, regardless of whether the model is loaded, while working cleanly
against a properly-classified embedding model. `text-embedding-nomic-embed-text-v1.5` is
correctly classified and verified working end-to-end. If you need Jina v3 specifically,
this needs a different serving stack (e.g. a dedicated embeddings server), not LM Studio.

### Local-model-adapted retry behavior (`src/knowledge_engine/llm_client.py`)

graphiti-core's default retry (`OpenAIGenericClient`) resends a failed call identically
after a backoff — correct for a remote API where failures are usually transient, wrong for
a local model at `temperature=0`, where a truncated/malformed response tends to reproduce
identically on retry. `LocalOpenAIGenericClient` caps `max_tokens` (6144, well below
graphiti's 16384 default — our schemas never legitimately need that much) and retries with
a corrective instruction instead of the identical prompt. This is applied automatically for
any local/`lmstudio` provider in `config.py::build_llm_client()`; remote providers are
unaffected. Measured impact: a real runaway-generation outlier that took 442s under the
default retry completed in 33s with this fix.

### Known performance characteristics, not bugs

Expect roughly **20-30s per episode** during ingestion on modest local hardware (measured:
median 25.6s/episode, RTX 4070 8GB laptop GPU, 109-episode real document). Each episode
triggers several sequential LLM calls (node extraction → per-typed-entity attribute
filling → summarization → edge extraction → dedup/resolution), and a single consumer GPU
serving one model can't match a hosted API's per-call latency. Tried batching episodes via
`add_episode_bulk()` for real parallelism — reverted (see the comment above the submission
loop in `pipeline.py`): ~16% faster, not worth `asyncio.gather`'s default
`return_exceptions=False` behavior discarding a whole batch's completed work when one
episode in it fails.

Episode submission is deliberately **sequential**, not parallel, for the same reason.

---

## How it works

```text
PDF / Markdown ──► Docling parse ──► layout segments ──► context blurbs ──► episodes
                                                                (region, GL/AGL stage, provenance)
                                                                       │
                                                                       ▼
                                          Graphiti on FalkorDB, one graph per region
                                                                       │
                     hybrid search + lifecycle filter + weighted RRF fusion + bounded traversal
                                                                       │
                                                                       ▼
                                                      MCP server (15 tools)
```

- **Ingestion** (`ingestion/`): Docling parses each document, `LayoutSegmenter` splits it into headings, paragraphs and tables, and an LLM (or a free heuristic) writes a short context blurb per segment. Each segment becomes a Graphiti episode tagged with its region, lifecycle stage (GL or AGL) and source document. Headings and boilerplate are skipped, and re-ingesting an unchanged file is a no-op.
- **Graph** (`graph/`): a fixed schema of entity and edge types, entity resolution, and `apply_gl_agl_policy` for facts where the GL and AGL versions of a document disagree.
- **Retrieval** (`retrieval/`): Graphiti hybrid search per region, a lifecycle filter, weighted reciprocal rank fusion across regions, and hop-limited graph traversal.
- **MCP** (`mcp/`): tools to search facts and entities, ingest or delete documents, compare documents, explore topics and trace how a fact changed over time. Answers carry provenance back to the source document and segment.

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

**`graphiti_core.Graphiti` has no `get_episodes` method.** It has `retrieve_episodes`,
whose `source` parameter is an `EpisodeType` enum (`text`/`message`/`json`), not a document
identifier, and there is no built-in "all episodes for this document" query at all. Code
that does `hasattr(client, "get_episodes")` before calling it will silently skip the branch
forever — this is exactly what happened to this project's cross-process ingestion
idempotency check, so it only ever worked within one process's in-memory cache. Fixed in
`ingestion/pipeline.py::_is_already_ingested()` by querying FalkorDB directly via
`EpisodicNode.get_by_group_ids()` and decoding each episode's provenance.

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

---

## Known gaps

- `graph/resolution.py` is built and tested but not yet called by the ingestion pipeline.
- `eval/run_eval.py` scores retrieval offline with a hash embedder, which tests the plumbing and re-ranking, not embedding quality. The fusion weights in `retrieval/tuning/weights.yaml` have not been tuned against a real embedder.
- Provenance identifies a document by file name, so two files with the same name in different folders collide.
- CI does not run the tests that need a live FalkorDB, the Drive corpus or a spawned MCP server (`tests/integration/`).
