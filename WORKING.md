# Working Notes — Epic 3 Retrieval

Running log of what has been built, how it works, and what is verified vs. still
open. Written for whoever picks this up later (including us, in two weeks).

Branch: `feature/retrieval` (branched off `feature/knowledge-graph`, **not** `main`)
Last updated: 2026-08-09

---

## 1. Where the project stands

Epic 2 (knowledge graph, Aimen) is complete and committed — `f8ad387`. That gives
us a working mapper, entity/edge schema, temporal policy, and 4 graph fixtures.
Epic 3 (retrieval) is what we are building on top of it.

| Ticket | What | Owner | State |
|---|---|---|---|
| DOC-23 | Cross-region question story (umbrella) | ABD | In Progress |
| DOC-24 | Configure Graphiti hybrid search | Mahad | In Progress |
| DOC-25 | Tune lexical/semantic weighting | Mahad | **Needs respec — see §5** |
| DOC-26 | Bound graph traversal hop limits | ABD | **Done, verified** |
| DOC-27 | Cross-region test question set | unassigned | To Do |
| DOC-28 | Evaluate fusion/re-rank | unassigned | To Do |

Two constraints we agreed to and have held to:

- **`config.py` is untouched.** Retrieval takes an injected Graphiti client, so
  nothing in Epic 3 needs to edit shared config. Avoids the highest-conflict file.
- **No merge to `main`.** `main` is still just `99a2fd7 initial commit`; all of
  Aimen's work lives on `feature/knowledge-graph`. We branch off that.

---

## 2. DOC-26 — how the hop limit actually works

Files: `src/knowledge_engine/retrieval/traversal.py`,
`tests/retrieval/test_traversal.py`

### The problem the ticket description got wrong

The scaffold told us to find a hop argument on `graphiti.search()`. **There isn't
one.** `search()` accepts only `query, center_node_uuid, group_ids, num_results,
search_filter, driver`. Depth is not reachable from it at all.

Depth lives on `bfs_max_depth` inside a `SearchConfig`, which is only reachable
via the lower-level `search_(query, config=...)`. So:

> **DOC-24 must call `search_(config=...)`, not `search()`.** A hop limit cannot
> reach `search()` by any route.

### The trap that makes this non-obvious

Graphiti reads `bfs_max_depth` only inside a guard:

```python
# graphiti_core/search/search.py — edge_search()
if EdgeSearchMethod.bfs in config.search_methods:
    ... edge_bfs_search(driver, origins, config.bfs_max_depth, ...)
```

The stock `EDGE_HYBRID_SEARCH_RRF` recipe ships with `bfs_max_depth=3` already
set but **`bfs` not in `search_methods`**. So the field is populated, looks
configured, and does absolutely nothing. Setting only the depth is inert.

`apply_hop_limit()` therefore does two things: sets the depth **and** appends the
bfs method so the guard passes.

### The API

```python
from knowledge_engine.retrieval.traversal import apply_hop_limit

bounded = apply_hop_limit(recipe, hop_limit=2)   # -> new SearchConfig
results = await graphiti.search_(query, config=bounded, group_ids=["AU"])
```

| Export | Purpose |
|---|---|
| `apply_hop_limit(config, hop_limit=None, cfg=None, enable_bfs=True)` | Returns a **new** bounded `SearchConfig` |
| `resolve_hop_limit(value, cfg=None)` | Clamps to `[1, 3]`, logs when it clamps |
| `describe_traversal(config)` | Dict for eval logs — shows whether bfs is actually on |
| `HopLimitConfig` | Bounds holder; rejects a ceiling above Graphiti's own max |
| `DEFAULT_HOP_LIMIT_CONFIG` | Ready-made default for DOC-24 |

### Design decisions worth remembering

- **`MAX_ALLOWED_HOPS = 3`, not the scaffold's 4.** Graphiti's own
  `MAX_SEARCH_DEPTH` is 3; a ceiling of 4 was unachievable. `HopLimitConfig`
  raises if you try to set a ceiling above it, so this can't silently drift.
- **Never mutates the input.** Recipes are shared module-level objects; mutating
  one bleeds into every other import site. We `model_copy(deep=True)` first.
  There is a test asserting the shared recipe is untouched.
- **Out-of-range clamps, doesn't raise.** A hop limit of 99 becomes 3 with a
  warning. Unbounded traversal is the failure mode being prevented, so degrading
  to the safe bound beats crashing a query.
- **`bool` is rejected.** `bool` subclasses `int`, so `True` would silently mean
  "1 hop". Explicit `TypeError` instead.
- **Idempotent.** Calling it twice does not add `bfs` to `search_methods` twice.

---

## 3. What is verified, and how

All checks below were run on `feature/retrieval` with `search.py` at its
untouched 91-line scaffold state.

| Check | Command | Result |
|---|---|---|
| DOC-26 unit tests | `pytest tests/retrieval/ -q` | 23 passed |
| Full suite (no Epic 2 regressions) | `pytest tests/ -q` | **42 passed** |
| Lint | `ruff check` | clean |
| Format | `ruff format --check` | clean |
| Types | `mypy --strict traversal.py` | no issues |

### The runtime proof

Unit tests asserting against your own helper prove very little. So the bounded
config was pushed through Graphiti's **real** `search()` with `edge_bfs_search`
spied on — no database, no API key:

| Requested hop_limit | Depth Graphiti's `edge_bfs_search()` received |
|---|---|
| 1 | 1 |
| 2 | 2 |
| 99 | 3 (capped, warning fired) |

That is the actual library consuming the bound. Reproduce it by monkeypatching
`graphiti_core.search.search.edge_bfs_search` with a spy and calling
`gsearch.search(...)` with an edge-only recipe.

### Something that trace caught

Graphiti embeds the query at `search.py:148` — `embedder.create(...)` — **before
any search stage runs**. With `embedder=None` nothing executes at all. This is a
DOC-24 concern, not DOC-26: hybrid search needs a working embedder or every query
dies before it reaches traversal.

### What is NOT verified

Whether bounded traversal returns *good* results on a real populated graph. The
mechanism is proven; the tuning is untouched. That is DOC-28's job — comparing
1 vs 2 vs 3 hops against the test question set.

---

## 4. Independence — why parallel work is safe

`traversal.py` imports only `logging`, `dataclasses`, and two `graphiti_core`
modules. **Zero project-internal imports.** It loads and passes all 23 tests
while `search.py` is still a bare scaffold of `pass` statements.

The dependency runs one way: **his file imports yours.** So DOC-24 and DOC-26
never touch the same file, and DOC-26 landing first unblocks DOC-24 rather than
colliding with it.

Suggested seam for the rest of the epic, to keep it that way:

```
tuning/     (DOC-25, Mahad)  -> profile: recipe + sim_min_score + reranker
traversal.py (DOC-26, ABD)   -> hop bound: bfs_max_depth + enable bfs
search.py   (DOC-24, Mahad)  -> the ONLY assembler; composes both, calls search_
```

One assembler avoids two owners mutating the same `SearchConfig`.

---

## 5. Open items

**DOC-25 needs respeccing before it starts.** The ticket specifies
`lexical_weight` / `semantic_weight` summing to 1.0. No such knob exists in
graphiti-core — grep the package, it returns nothing. Graphiti fuses BM25 and
cosine with **Reciprocal Rank Fusion**, which is rank-based and takes no weights.

The real levers on `EdgeSearchConfig` are:

- `search_methods` — which retrievers run
- `reranker` — `rrf` / `mmr` / `node_distance` / `episode_mentions` / `cross_encoder`
- `sim_min_score` — default 0.6
- `mmr_lambda` — default 0.5

Respec as "select a recipe + tune `sim_min_score` / reranker", not "set weights".

**FalkorDB has no search-everywhere call.** Each `group_id` is a separate FalkorDB
database. A `search()` with `group_ids=None` hits only the default database —
where nothing was ever written, since episodes go to region-named databases. It
returns `[]` and looks like broken retrieval. Cross-region search must pass the
region list explicitly. This matters directly for DOC-23.

**`eval/openrouter_client.py` is written but never run.** Committed in `de97fcb`.
The untested part is whether free-tier rate limits survive ingesting 13 episodes.
Needed before DOC-27/28 can work against a real graph.

**`docs/sample-docs/` is gitignored.** Aimen's `eval/test_real_graph.py` expects
PDFs that are not in the repo, so it will not run for us as-is. Use the committed
fixtures in `tests/fixtures/graph/` instead.

**`eval/test_real_graph.py` search half has never run.** Lines 131 and 140 call
`graphiti.search(query, group_id="US")` — singular. `search()` takes `group_ids`
as a **list**; that call raises `TypeError`. The ingestion half is fine.

---

## 6. Environment notes

- Python 3.11, `uv` for deps, venv at `.venv/`
- There is **no `retrieval` extra** — `uv sync --extra retrieval` fails. Use
  `--extra graph`.
- `redis` is pinned to `>=8.0.1,<8.1.0` in `pyproject.toml`. redis 8.1.0 added a
  `himport_registry` kwarg that `redis.asyncio` injects into the connection pool;
  falkordb's `Is_Cluster()` copies those pool kwargs into the **sync**
  `redis.Redis()`, which rejects it:
  `TypeError: Redis.__init__() got an unexpected keyword argument 'himport_registry'`
  This makes `FalkorDriver()` unconstructable — nothing can reach the graph at
  all. `uv sync` itself was fine; the failure is at runtime. Do not raise the pin
  without checking `FalkorDriver(host=..., port=...)` still constructs.
- Run tests with `.venv/Scripts/python.exe -m pytest tests/ -q`

---

## 7. Next steps

1. Commit DOC-26 (`traversal.py`, `test_traversal.py`, `CLAUDE.md`), push to
   `feature/retrieval`.
2. Tell Mahad the two DOC-24 facts: use `search_(config=...)`, and call
   `apply_hop_limit` or traversal silently never happens.
3. Get DOC-25 respecced with whoever owns the ticket wording.
4. Assign DOC-27. `eval/test_questions.yaml` already exists with Q001–Q007 and
   the 4 committed fixtures already cover the AU/MY/UK scenarios — this is a
   wiring job, not an authoring job.
5. Smoke-test `openrouter_client.py` against a real FalkorDB before DOC-28.
