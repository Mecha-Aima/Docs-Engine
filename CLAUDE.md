# CLAUDE.md — Docs-Engine

Multi-region enterprise knowledge engine: Docling ingestion → Graphiti temporal
graph → MCP exposure. See [`docs/implementation-plan.md`](docs/implementation-plan.md).

---

## Current state (2026-08-09)

| Epic | Status |
|---|---|
| Epic 1 Ingestion | **Not built.** `ingestion/pipeline.py` raises `NotImplementedError`. |
| Epic 2 Graph/Mapping | **Done** (Aimen). Mapper, schema, temporal, resolution, governance, fixtures. |
| Epic 3 Retrieval | **In progress** — this is our work. |
| Epic 4 MCP | Scaffolds only. |

Because Epic 1 isn't done, **retrieval is built and evaluated against synthetic
data** loaded through Epic 2's mapper. When real ingestion lands, the data source
swaps — the retrieval code does not.

### Branches

- `main` — still at `99a2fd7 initial commit`. Scaffolds only. **Do not branch from it.**
- `feature/knowledge-graph` — Aimen's Epic 2.
- `feature/retrieval` — **our working branch.** Has the mapper + retrieval scaffolds.

Branch from `feature/retrieval`. No merge to `main` is needed to work.

### Ticket ownership (Epic 3)

| Ticket | Owner | File |
|---|---|---|
| DOC-23 (story) | ABD | closes when 24–28 work; not coding work |
| DOC-24 hybrid search | Mahad | `retrieval/search.py` |
| DOC-25 tuning | Mahad | `retrieval/tuning/` — **respec needed, see below** |
| DOC-26 hop limits | ABD | `retrieval/traversal.py` — **done** |
| DOC-27 test questions | unassigned | `eval/` — questions already written; needs a runner |
| DOC-28 fusion eval | ABD | `eval/` |
| DOC-37 pipeline design | Moiz | blocks 24/38/39 |
| DOC-38 BM25 index | Mahad | check with Moiz first — Graphiti may already do this |
| DOC-39 fusion/re-rank | ABD | |

---

## Rules

1. **Never edit `src/knowledge_engine/config.py`.** Highest merge-conflict-risk
   file in the repo; owned jointly by DOC-16 and DOC-32. Import from it, don't
   change it. Provider wiring belongs to DOC-32, not to us.
2. **Never edit anything under `graph/`, `ingestion/`, or `mcp/`.** Other tracks.
3. **Inject the Graphiti client, never import it inside `retrieval/`.**
   `KnowledgeSearcher.__init__(self, graphiti_client, ...)`. This is what keeps
   `config.py` untouched and lets tests run with a fake and no DB.
4. **Verify API claims against the installed package before building on them.**
   Several scaffold docstrings describe APIs that don't exist (see below).
   `.venv/Lib/site-packages/graphiti_core/` is the source of truth.
5. **Generate outputs from the real graph rather than assuming shapes.** Run the
   probe, read `eval/probe_report.json`, then design against what came back.
6. Run `pytest tests/ -v` and `ruff check` before opening a PR.

---

## Verified facts about graphiti-core 0.29.3

Checked directly against the installed package. Several contradict the scaffold
docstrings, which were written before the library was pinned.

### Search API

```python
search(query, center_node_uuid=None, group_ids=None,
       num_results=10, search_filter=None, driver=None) -> list[EntityEdge]

search_(query, config=SearchConfig, group_ids=None, center_node_uuid=None,
        bfs_origin_node_uuids=None, search_filter=None, driver=None) -> SearchResults
```

- `search()` returns a bare `list[EntityEdge]` with **no relevance scores**.
  Scores live on `SearchResults.edge_reranker_scores`, so anything needing a
  score must use `search_()`.
- `_search()` is deprecated; it forwards to `search_()`.

### group_ids — the silent-empty-result trap

On FalkorDB **each `group_id` is a separate database**. A search with no
`group_ids` hits the driver's default database (`default_db`) and returns `[]` —
no error, just empty, on a graph full of data.

- `add_episode(group_id="AU")` — singular, a string.
- `search(group_ids=["AU"])` — plural, a **list**. Passing `group_id=` is a `TypeError`.
- Cross-region = `group_ids=["AU","MY","UK","IN"]`. The `handle_multiple_group_ids`
  decorator fans out per graph and merges via `SearchResults.merge`.
- There is no "search everywhere" call.

### Traversal depth (DOC-26)

- `search()` has **no** hop/depth parameter. The scaffold's `num_hops`/`max_depth`
  guess was wrong.
- Depth is `bfs_max_depth` on `EdgeSearchConfig`/`NodeSearchConfig`, reachable
  only via `search_(config=...)`.
- **`bfs_max_depth` is inert unless `search_methods` includes `bfs`** — it is read
  only inside `if EdgeSearchMethod.bfs in config.search_methods`. The stock RRF
  recipes omit `bfs`, so setting depth alone does nothing.
- Graphiti's own ceiling is `MAX_SEARCH_DEPTH = 3`. The scaffold's `MAX_ALLOWED_HOPS = 4`
  was above that and unachievable.
- BFS self-seeds: when `bfs_origin_node_uuids` is None it expands from the source
  nodes of the lexical/semantic hits, so no center node is required.

### Fusion has no weights (DOC-25 respec)

Graphiti fuses BM25 and cosine with **Reciprocal Rank Fusion**, which is
rank-based. There is no `lexical_weight` / `semantic_weight` anywhere in the
package. The `weights.yaml` summing to 1.0 in the `tuning/` scaffold cannot be
implemented.

Real levers on `EdgeSearchConfig`: `search_methods`, `reranker`
(`rrf` / `mmr` / `node_distance` / `episode_mentions` / `cross_encoder`),
`sim_min_score` (default 0.6), `mmr_lambda` (default 0.5).

DOC-25 should be respecced as "select recipe + tune min_score/reranker". Note
this makes it nearly identical to DOC-28 — decide whether to merge them.

### Recipes are shared singletons

Always `model_copy(deep=True)` before mutating a recipe from
`search_config_recipes`. Mutating in place leaks into every other importer.

### Provenance on results

`EntityEdge` carries `uuid`, `group_id`, `fact`, `name`, `episodes`, `valid_at`,
`invalid_at`, `expired_at`, `attributes`, `source_node_uuid`, `target_node_uuid`.

- **`group_id` is a first-class field**, so region comes free:
  `is_cross_region = edge.group_id != requested_region`.
- `lifecycle_stage`, `page_range`, `source_document_id` are **not** top-level
  fields. Aimen's custom edge types define them, and Graphiti stores custom edge
  fields in `attributes` — but whether they arrive populated is **unverified**.
  Run the probe and check `attribute_keys` before designing `SearchResult`.
  If empty, fall back to parsing the pipe-delimited `source_description` built by
  `graph/mapper.py`.

---

## Environment

### Dependency pin — redis

`pyproject.toml` pins `redis>=8.0.1,<8.1.0`. redis 8.1.0 added a
`himport_registry` kwarg that `redis.asyncio` injects into the connection pool;
falkordb's `Is_Cluster()` copies those kwargs into the **sync** `redis.Redis()`,
which rejects it:

```
TypeError: Redis.__init__() got an unexpected keyword argument 'himport_registry'
```

This makes `FalkorDriver()` unconstructable — nothing can reach the graph. Do not
raise the pin without verifying `FalkorDriver(host=..., port=...)` constructs.

### LLM + embeddings

`config.py` returns `Graphiti(graph_driver=driver)` with no `llm_client`,
`embedder`, or `cross_encoder`, so Graphiti falls back to OpenAI defaults reading
`OPENAI_API_KEY`. **`LLM_PROVIDER` and `LLM_API_KEY` in `.env` are currently dead
config** — wiring them is DOC-32's job.

`eval/openrouter_client.py` is the eval-only override that runs everything on
OpenRouter free models without touching `config.py`. Verified against the live API:

- OpenRouter **does** serve `/api/v1/embeddings`; `nvidia/nemotron-3-embed-1b:free`
  returns 2048-dim vectors at zero cost.
- That model is not in the `/models` listing — the collections page is the source.
- It returns **2048** dims but Graphiti's `EmbedderConfig` defaults to 1024 and
  **truncates**. The dimension is pinned; changing the embedding model means
  changing that number *and* wiping the graph.
- The openai SDK sends `encoding_format="base64"` by default, which Nvidia
  embeddings reject (400). The override subclasses the embedder to force `float`.
- Free chat models honour `response_format: json_schema`, which extraction needs.
- Free models are rate-limited; on 429s switch to `deepseek/deepseek-v4-flash`
  (~$0.08/1M — cents for this dataset).

Status: written, **not yet run end to end**.

### Local setup

```bash
docker compose -f infra/docker-compose.yml up -d falkordb
uv sync --extra graph --group dev
uv run python eval/synthetic_data/load_episodes.py   # 13 episodes
uv run python eval/probe_outputs.py                  # -> eval/probe_report.json
```

`docs/sample-docs/` is gitignored, so Aimen's Tesla/GitLab PDFs are not in the
repo and `eval/test_real_graph.py` cannot run as-is. Use the committed fixtures.

Note: `eval/test_real_graph.py` calls `search(query, group_id="US")` (singular) in
two places — that raises `TypeError`. Its ingestion half is fine; the search half
has never run.

---

## Synthetic data

- `tests/fixtures/graph/*.json` — Aimen's 4 committed fixtures (AU GL, AU AGL
  supersession, MY absent, UK policy).
- `eval/synthetic_data/episodes.json` — 9 more, same format, 13 total across
  AU/MY/UK/IN. Built to provoke specific behaviours:
  - **paraphrase pair** — AU "proximity-based intersection sensor" vs UK
    "collision avoidance module", neither using the other's words (tests whether
    semantic search bridges regional vocabulary)
  - **numeric contradiction** — GL 4.0m vs AGL 5.5m on the same capability
    (tests GL→AGL supersession)
  - **near-miss distractors** — a maintenance episode with no battery content, so
    the negative control question has something tempting to wrongly match

`eval/synthetic_data/load_episodes.py` loads them through Epic 2's
`build_episode_kwargs` — the frozen episode contract. Supports `--dry-run`
(free, no LLM calls), `--region`, `--source`.

### Episode contract (frozen — from `graph/mapper.py`)

```python
name        = f"{source_document_id}:{segment_id}"
group_id    = str(region)          # BARE code: "AU", not "region_AU"
source      = EpisodeType.text
source_description = "{filename} | region=… | lifecycle=… | section=… | pages N-M | type=…"
```

Note the skill docs and the `check_feature_exists` scaffold both use
`group_id=f"region_{region}"` — **wrong for this repo.** Bare codes only.

---

## Working agreement

- Small branches off `feature/retrieval`, one ticket per PR.
- Separate files per owner; the only cross-file contract is
  `apply_hop_limit(config, hop_limit, config) -> SearchConfig`
  (`traversal.py` → `search.py`), already agreed and matching on both sides.
- Unit tests use a fake client — no DB, no API key. Follow the `FakeSegment` /
  `FakeMetadata` pattern in `tests/graph/test_mapper.py`.
- Don't commit `.env` or real keys.
