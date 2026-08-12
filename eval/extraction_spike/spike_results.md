# Phase 0 Validation Spike — Results

**Ticket:** DOC-33 · **Branch:** `feature/mcp` · **Date:** 2026-08-10
**Stack:** graphiti-core 0.29.3 · FalkorDB (Docker, `falkordb/falkordb:latest`) · mcp 2.0.0 · Python 3.11.9

## Verdict

**Proceed with Graphiti.** The three things the architecture rests on — schema-flexible
typed extraction, region partitioning, and temporal supersession — are all present and
behave as the implementation plan assumes. Nothing found here undermines the "build on
Graphiti" decision.

But several of its integration behaviours are materially different from what the plan
describes, and two of those would have produced silently wrong answers rather than errors.
All are fixed or mitigated in this branch except one — a FalkorDB segfault (Finding 5)
that is upstream's to fix and needs a decision from DOC-16. These findings are the real
output of this spike.

| Phase 0 question | Status |
|---|---|
| (a) Custom entity/edge types behave as expected | **Validated** — all 8 entity types and all 8 edge types were used by real extraction |
| (b) `group_id` querying works as documented | **Validated, with a significant correction** — see Finding 1 |
| (c) GL→AGL contradiction triggers temporal supersession | **Validated** — Graphiti closed the GL edge on its own |
| (d) Provenance survives the round trip *(added)* | **Validated, after a workaround** — see Finding 2 |

Automated result: **19/19 checks pass in live mode**, 19/19 in offline mode.

```
uv run python eval/extraction_spike/spike.py --mode live --clear      # real extraction
uv run python eval/extraction_spike/spike.py --mode offline --clear   # no API key, no cost
```

Live run, `google/gemini-2.5-flash-lite` via OpenRouter, 18 chunks:

| | |
|---|---|
| Entities extracted | 54 |
| Facts (edges) extracted | 74 |
| Entity types used | all 8 — Capability, Document, Event, Organization, Policy, Process, Product, Requirement |
| Edge types used | all 8 — DEPENDS_ON, GOVERNED_BY, IMPLEMENTS, MENTIONED_IN, OWNED_BY, PART_OF, RELATED_TO, SUPERSEDES |
| Off-schema edge types proposed | **15** — see Finding 8 |
| Ingestion wall time | 2416 s (~40 min), ~134 s/chunk |

**The headline result for (c):** the spike did nothing to force it. Graphiti recognised
that `MY-AGL-011` contradicted `MY-GL-003` and closed the earlier edge itself:

```
fact: The Lateral Obstacle Alert threshold of 1.8 m applies to all Aruna X5 trim levels…
valid_at=2025-03-14   invalid_at=2025-07-22
```

The 1.8 m fact is filtered out of a default search and returned by
`include_superseded=true` with its window intact. That is the mechanism §5.4's conflict
policy is built on, working on real extracted data.

**The 40-minute number deserves attention.** That is ~134 s per chunk on 18 small chunks,
and it is latency, not just cost — Graphiti makes several sequential LLM calls per episode
(extract nodes, resolve nodes, extract edges, resolve/invalidate edges, extract
attributes). Extrapolated naively, a 500-chunk corpus is ~18 hours single-threaded. This
makes the plan's §8.2 point 2 recommendation (batch ingestion as a background job, never
in a request path) non-negotiable, and it means Phase 1 needs concurrency —
`Graphiti(max_coroutines=...)` and parallel documents — as a first-class concern rather
than a later optimisation.

---

## What was run

18 hand-written chunks (`sample_chunks.yaml`) modelled on real GL/AGL automotive
documentation across three regions — 14 GL, 4 AGL, in MY / AU / UK. The corpus is
constructed to reproduce the two failure modes from implementation plan §1 rather than
just to be sample text:

- **Cross-region gap.** `MY-GL-002` states side approach detection is out of scope for
  Malaysia. `AU-GL-004` documents it fully — under a different name. A Malaysia-scoped
  query must not find it; a cross-region query must.
- **Lifecycle contradiction.** `MY-GL-003` fixes the Lateral Obstacle Alert at 1.8 m.
  `MY-AGL-011`, four months later, raises it to 2.5 m and says so explicitly.
- **Vocabulary drift.** The same capability appears as "Collision Avoidance Module" (MY),
  "Proximity-Based Intersection Sensor" (AU), and "Forward and Lateral Hazard Detection"
  (UK) — the §5.5 entity-resolution problem in miniature.

The spike has two modes. **Live** does real LLM extraction. **Offline** writes the
hand-authored triples in the YAML directly, using a deterministic local embedder, and
makes no network calls at all. Everything reported below is from offline mode; see "What
is still open" for exactly what that does and does not establish.

---

## Findings

### 1. On FalkorDB, a `group_id` is a separate graph — not a property filter

This is the most consequential finding, and it changes how §5.3 should be read.

Implementation plan §5.3 says region-scoped and cross-region queries are "native query
patterns Graphiti already supports". True, but not the way it implies. Graphiti's
`@handle_multiple_group_ids` decorator (`graphiti_core/decorators.py:29`) clones the
driver onto **a FalkorDB graph named after each group_id** and merges results. Three
consequences:

**`group_ids=None` does not mean "all regions".** It means "whatever graph the driver
currently points at". Every episode ingested under a region group_id is invisible to it.
Observed directly: a cross-region search returned 9 hits while the same query scoped to
`["MY"]` returned 0 — the reverse of what you would expect, because the unscoped query was
reading a different graph entirely.

**`add_episode` mutates the shared client.** When `group_id` differs from the current
database it reassigns `self.driver` *and* `self.clients.driver` in place
(`graphiti.py:~1080`). On a long-lived MCP server with one shared client, the "current"
database is therefore whichever region was written last. Any unqualified lookup reads from
an arbitrary region — and returns plausible-looking wrong data rather than an error.

**Querying a region with no data is fatal, not empty.** Graphiti issues reads with
`routing_='r'`, i.e. `GRAPH.RO_QUERY`, and a read-only query cannot create the graph key
it is missing:

```
ResponseError: Invalid graph operation on empty key
```

Depending on where it lands this surfaces as that error or as
`ConnectionError: Connection closed by server`, and because the connection is shared it
can take neighbouring queries down with it. With `KNOWN_REGIONS=AU,MY,UK,IND` and nothing

ingested for IN, *every cross-region search fails* — the single most important query the
product makes.

**Fixed in this branch** (`mcp/handlers.py`): omitted region filters expand to the full
known-region list before reaching Graphiti; every direct node/edge lookup routes through
`_driver_for_region()`; regions with no ingested episodes are filtered out by a cheap
`count(e:Episodic)` probe before querying, with per-region exception guards behind that.

**Also worth knowing:** `FalkorDriver.clone()` is not a cheap view. It constructs a whole
new `FalkorDriver`, whose constructor schedules `build_indices_and_constraints()` as a
background task whenever an event loop is running. Cloning once per region per request
fired ~40 concurrent `CREATE INDEX` statements per region down one shared Redis
connection and killed it. Region drivers are now created once and cached per client.

**Implication for the team:** Neo4j does not behave this way — there, `group_id` is a real
property filter on one database. If FalkorDB's per-graph model becomes awkward, the swap
to Neo4j (plan §8.1's stated fallback) also removes this whole class of problem. Worth
weighing before Phase 2 adds more regions.

### 2. `EpisodicNode.episode_metadata` is a dead field — provenance rides in `source_description`

The obvious place to hang provenance is `EpisodicNode.episode_metadata: dict[str, Any]`.
It cannot be used:

```
$ grep -rn "episode_metadata" graphiti_core/
graphiti_core/nodes.py:329:    episode_metadata: dict[str, Any] | None = Field(
```

Declared once and never referenced again. `EpisodicNode.save()` builds an explicit
`episode_args` dict that omits it, every backend's `get_episode_node_save_query()` writes a
fixed property set that omits it, and `add_episode()` does not accept the argument at all.
Anything written there is dropped on save and always reads back `None`.

The persisted, round-trippable properties on an Episodic node are exactly: `uuid`, `name`,
`group_id`, `source`, `source_description`, `content`, `entity_edges`, `created_at`,
`valid_at`.

**Fix:** provenance is encoded as compact JSON in `source_description`, with a version
marker (`mcp/provenance.py`). The rest maps onto native fields — region → `group_id`,
document date → `valid_at`, segment label → `name`. Verified: 18/18 episodes round-trip
with region, lifecycle stage, filename, section, and page range intact.

**Action for DOC-10/DOC-11:** the ingestion pipeline must write `source_description` using
`encode_provenance()`. Anything else and the MCP layer degrades to
`provenance_available: false` — it stays up, but "where did this fact come from" stops
being answerable, which plan §4 calls the single most consequential thing in the project.

### 3. Graphiti's MCP server is not importable — plan §7 needs amending

Plan §7 says to "extend Graphiti's existing MCP server". It is not part of the
`graphiti-core` PyPI distribution — there is no `graphiti_core/mcp/`. It ships in the
GitHub repo as a standalone application under `mcp_server/` with its own pyproject. So
`from graphiti_core.mcp import register_graphiti_tools` cannot work.

Options were to vendor their directory or to build the same tool surface on
`graphiti-core` directly. **This branch does the latter**, because their tools return facts
as bare strings with no source attribution — the one thing this project cannot do without —
and because the tool bodies are thin wrappers over `search_()` and `add_episode()`. The
real work is the provenance join, which their server does not do. Vendoring remains the
fallback if their exact tool names are ever needed for client compatibility.

### 4. Two dependency and startup defects

**`redis 8.1.0` cannot talk to `falkordb 1.6.2` at all.**

```
TypeError: Redis.__init__() got an unexpected keyword argument 'himport_registry'
```

redis 8.1.0 added HIMPORT and stores a `himport_registry` entry in the *async* pool's
`connection_kwargs`; falkordb's `Is_Cluster()` probe copies those kwargs verbatim into a
*synchronous* `redis.Redis(**kwargs)`, which has no such parameter. `FalkorDriver()` raises
before any query runs. The README's "redis 8.x is fully compatible" note is wrong.
`pyproject.toml` now pins `redis>=8.0.0,<8.1.0`; 8.0.1 is verified working.

**Graphiti's default cross-encoder demands `OPENAI_API_KEY` regardless of provider.**
`Graphiti.__init__` constructs `OpenAIRerankerClient()` when none is passed, which builds
an `AsyncOpenAI()` with no arguments and raises `OpenAIError: Missing credentials`. With
any non-OpenAI provider configured the client cannot be constructed, and the error names
neither reranking nor the provider. `config.py` now always passes an explicit cross-encoder
and falls back to a stand-in that fails at *call* time with an explanatory message. The
RRF search recipes used throughout never call it.

### 5. Open defect: FalkorDB segfaults on a query Graphiti issues routinely

Not our bug and not worked around at source — but it takes the database down, so it needs
to be on the record.

Against a graph named `IN`, this query — the body of `EpisodicNode.get_by_group_ids`,
which every region-scoped read runs — crashes the server:

```cypher
MATCH (e:Episodic) WHERE e.group_id IN $g RETURN DISTINCT e.uuid AS uuid ORDER BY uuid DESC
```

```
# Redis 8.6.3 crashed by signal: 11, si_code: 1
/var/lib/falkordb/bin/falkordb.so(QueryNode_AddChildren+0xc4) [0x74d790b4f984]
```

SIGSEGV in FalkorDB's query planner. The container restarts (`restart: unless-stopped`)
and RDB persistence means no data is lost, but every in-flight query on the shared
connection fails with `ConnectionError: Connection closed by server` — including
queries against unrelated regions.

Reproduction is deterministic. What was ruled out by bisection:

| Case | Result |
|---|---|
| Graph `IN`, empty | **crash** |
| Graph `IN`, containing an Episodic node | **crash** |
| Graph `INWITHDATA`, same node, same query | ok |
| Graph `EMPTYTEST`, empty, ordinary name | ok |
| Graphs `AS`, `IS`, `SG` (other Cypher keywords / codes) | ok |
| Graphs `AU`, `MY`, `UK` (populated, graphiti-built) | ok |
| Simpler queries against `IN` (`count(e)`, plain `MATCH … RETURN`) | ok |

So it is specific to the graph named `IN` in combination with
`RETURN DISTINCT … ORDER BY <alias>`, and it is **not** a general "Cypher keyword as graph
name" rule — `AS` and `IS` are fine. The exact trigger was not isolated further; that is
FalkorDB's to find.

`IN` is not a contrived name. It is the ISO code for India, one of the four regions in the
plan's own example and in `.env.example`'s default `KNOWN_REGIONS`.

**Mitigation in this branch:** regions with no ingested episodes are skipped before any
region-scoped read, using a `count(e:Episodic)` probe chosen specifically because it does
*not* reproduce the crash. That removes the failure for the empty-region case, which is
the one this project hits. It does **not** protect a populated `IN` region — so:

**Recommendation:** avoid `IN` as a region code until this is understood. Either use `IND`,
or prefix all group_ids (`region-IN`), which immunises the scheme against every name
collision at once. The prefix option is the more durable fix but changes the §5.3 group_id
convention, so it belongs to DOC-16 rather than this ticket. This is also real input to the
FalkorDB-vs-Neo4j decision: a planner segfault reachable from a routine read is a different
class of risk from the latency difference §8.1 weighs.

### 6. Budget-model extraction: only one of five configurations works

Implementation plan §8.2 point 4 asks for candidate models to be compared on real chunks
before committing. Done, via OpenRouter, one identical episode per configuration
(`MY-GL-004`, with the full custom entity/edge schema attached):

| Model | Structured output | Result |
|---|---|---|
| `google/gemini-2.5-flash-lite` | `json_schema` | **OK** — 7 entities, 7 facts |
| `google/gemini-2.5-flash-lite` | `json_object` | FAIL — `ValidationError: EdgeDuplicate` |
| `openai/gpt-5-nano` | `json_schema` | FAIL — `400 invalid_json_schema` |
| `openai/gpt-5-nano` | `json_object` | FAIL — `ValidationError: ExtractedEntities` |
| `deepseek/deepseek-v4-flash-0731` | `json_object` | FAIL — FalkorDB rejected nested attribute values |

Two distinct causes, both worth knowing:

**`json_object` mode is not a usable fallback.** In that mode graphiti injects the schema
into the prompt instead of using constrained decoding, and every budget model tried
returned output that failed Pydantic validation — or, in DeepSeek's case, output whose
nested attribute values FalkorDB refused to store (`Property values can only be of
primitive types or arrays of primitive types`). This is exactly the malformed-structured-
output failure mode §8.2 point 4 predicts, and it is severe enough that constrained
decoding should be treated as a requirement, not a preference.

**OpenAI-family models cannot be used through a passthrough provider.**
`OpenAIGenericClient` builds its `response_format` schema without emitting
`additionalProperties: false`, which OpenAI's strict mode requires, so `json_schema` 400s
before the model sees anything:

```
Invalid schema for response_format 'ExtractedEntities': In context=(),
'additionalProperties' is required to be supplied and to be false.
```

Neither mode works for them via OpenRouter. Use a non-OpenAI model, or the direct `openai`
provider — which takes graphiti's `OpenAIClient` path and generates a correct strict schema.

`config.py` now defaults to `json_schema` (with `json_object` only for direct DeepSeek,
which does not implement `json_schema` at all) and exposes `LLM_STRUCTURED_OUTPUT_MODE` to
override. The working configuration is recorded in `.env.example`.

**Cost:** the full 18-chunk live run on `gemini-2.5-flash-lite` is a few cents. Extraction
cost is not a constraint at spike scale; it becomes one at corpus scale (§8.5).

### 7. Open extraction proposes far more edge types than it reuses

The live run used all 8 declared edge types — and invented 15 more:

```
ADMINISTERED_BY, DEFERRED, DELIVERED_ON, DISTRIBUTES,
EVALUATION_OF_IMPLEMENTATION_OPENS_ASSESSMENT_OF, EXCLUDED_FROM, FUSES_WITH,
GOES_LIVE_IN, ISSUED_BY, IS_A, MANDATES, MANUFACTURED_BY, NOT_CERTIFIED_ON,
REGIONAL_VARIANT_OF, REMAINS_UNCERTIFIED_IN
```

Nearly 2:1 off-schema to in-schema, from 18 chunks. This is the §5.2 governance problem
arriving immediately rather than eventually, and it splits three ways:

- **Genuinely useful, should probably be promoted:** `ISSUED_BY`, `ADMINISTERED_BY`,
  `MANUFACTURED_BY`, `MANDATES`, `REGIONAL_VARIANT_OF`. These are real distinctions the
  eight generic types flatten into `OWNED_BY` / `RELATED_TO`.
- **Redundant with an existing type:** `IS_A` (≈ `PART_OF`), `DISTRIBUTES` and
  `DELIVERED_ON` (≈ `OWNED_BY` / `IMPLEMENTS`), `FUSES_WITH` (≈ `DEPENDS_ON`).
- **Not relationship types at all:** `EXCLUDED_FROM`, `NOT_CERTIFIED_ON`, `DEFERRED`,
  `REMAINS_UNCERTIFIED_IN`, `GOES_LIVE_IN` encode *status* as an edge name, and
  `EVALUATION_OF_IMPLEMENTATION_OPENS_ASSESSMENT_OF` is a sentence. Status belongs in the
  `Capability.status` property the schema already defines.

Two things follow. First, `edge_type_map` was left fully permissive for the spike; the
negation cases argue for tightening it, since a graph where "X is not certified in MY" is
an edge is one where a naive traversal reads a negation as a fact — actively dangerous for
a support-facing tool. Second, the volume confirms §5.2's call for human review before
promotion, but at ~15 new types per 18 chunks a purely manual queue will not survive the
first few hundred documents. DOC-22 should plan for grouping/deduplicating proposals, not
just listing them.

The spike now prints this list on every run (`check (a)`), so it is visible rather than
silently accumulating in the graph.

### 8. Smaller startup and dependency defects

**`pydantic-settings`:** JSON-decodes complex-typed fields before validators run, so
the `KNOWN_REGIONS=AU,MY,UK,IN` form documented in `.env.example` raised a
`JSONDecodeError` at import. Fixed with `Annotated[list[str], NoDecode]`.

**`FalkorDriver` index race:** constructing it inside a running event loop auto-schedules
an index build; calling `build_indices_and_constraints()` again immediately runs a second
set of `CREATE INDEX` statements concurrently over the same connection and drops it.
`config.ensure_indices()` awaits the driver's own task first.

**`get_fallback_llm_client` was missing:** `ingestion/blurbs/blurb_generator.py` imports it
from `config`, and no branch defined it. The import is function-scoped so it fails at call
time rather than at startup, which is why it survived. Implemented during the merge
(NVIDIA NIM via `FALLBACK_API_KEY`), along with the `fallback_llm_model` /
`fallback_api_key` settings it expects.

---

## What the checks actually proved

All against a real FalkorDB container, via the MCP handlers rather than raw Graphiti calls
— so these are end-to-end results for the query layer, not library-level ones.

**Region partitioning (b).** A search scoped to `["MY"]` returned 4 hits, all `group_id`
`MY`. The same query unscoped returned 10 hits across `AU`, `MY`, `UK`. The §1 scenario
resolves correctly: querying side-approach detection from Malaysia's perspective surfaces
the Australian documentation. An unknown region code returns `INVALID_ARGUMENT` rather than
an empty result — so "no data" and "you typo'd the region" stay distinguishable.

**Temporal read path (c).** With the GL edge closed (`invalid_at` set), the default search
returns only the AGL fact; `include_superseded=true` returns both, with the GL fact's
window intact (`valid_at=2025-03-14`, `invalid_at=2025-07-22`). History is filtered, not
deleted. Facts are matched by their source document's lifecycle stage rather than by
substring — the AGL text reads *"triggers at 2.5 m, increased from 1.8 m"*, so a naive
`"1.8 m" in fact` test matches the replacement as well as the thing it replaced. That
mistake caused two false failures in an earlier run of this spike; worth remembering when
writing the Phase 3 eval set.

**Provenance (d).** 13/13 returned facts carried decoded provenance; 18/18 episodes
round-tripped. Sample citation:

```
MY_GoLive_ADAS_Thresholds_v1.0.pdf · MY/GL · 4. Sensor Configuration > 4.2 Alert Thresholds · p.18 · 2025-03-14
```

Both GL and AGL stages are present and distinguishable. Malformed and foreign
`source_description` values decode to `None` and surface as `available: false` with the raw
string, rather than raising.

**MCP surface.** All 7 tools register with generated input and output schemas and were
exercised over a real MCP client session: `graph_status` reported
`{backend: falkordb, connected: true, group_ids: [AU, MY, UK], episode_count: 18}` (IN
correctly skipped), `list_episodes` returned citations across regions, and a bad region
returned `INVALID_ARGUMENT`. With a placeholder API key, `search_facts` returned
`UPSTREAM_MODEL_ERROR` with the provider's 401 while the non-LLM tools kept working —
the error taxonomy separating database from model failures, working as intended.

---

## What is still open

The four Phase 0 questions are answered. Three things this spike touched but did not
settle:

1. **Extraction *accuracy*, as opposed to extraction working.** All 8 entity types were
   used, but typing is visibly imperfect at the flash-lite tier: "Collision Avoidance
   Module" came back as `Product` rather than `Capability`, and bare "radar" was promoted
   to a `Product` entity of its own. Good enough to validate the architecture; not yet
   measured against a labelled expectation. Phase 1 should add a small
   expected-entities/expected-facts fixture per chunk so accuracy becomes a number that
   can regress, rather than something read off a console.

2. **Cross-region entity resolution (§5.5) — still the hardest problem.** The corpus is
   built for it ("Collision Avoidance Module" / "Proximity-Based Intersection Sensor" /
   "Forward and Lateral Hazard Detection" are the same thing in three regions), and the
   live run gives the first real data point: they were **not** merged. Expected — on
   FalkorDB each region is a separate graph, so entity resolution never compares across
   them. Cross-region identity therefore cannot be Graphiti's default resolution at all;
   it needs the alias list §5.5 calls for, applied at query time or by an explicit linking
   pass. That is a Phase 2 design question and it is bigger than the plan assumes.

3. **A second model for comparison.** Finding 6 compared five configurations, but only one
   survived to produce a graph, so there is no quality comparison between two *working*
   models — only a working/not-working matrix. Worth one more live run on a mid-tier model
   to see how much the typing errors in (1) are the model rather than the prompt.

Re-run at any time:

```bash
uv run python eval/extraction_spike/spike.py --mode live --clear
```

---

## Handover

**To DOC-17 / DOC-18 (graph schema).** `spike_schema.py` holds candidate definitions for
all eight entity and eight edge types, written against the verified 0.29.3 API: custom
types are plain `pydantic.BaseModel` subclasses that describe only the *extra* attributes
to extract — they do not subclass `EntityNode`/`EntityEdge`, and must not redeclare `uuid`,
`name`, `group_id`, `summary`, or `created_at`. Class docstrings are fed to the extraction
LLM as the type definition, so they are prompt text. `edge_type_map` gates which edge types
may connect which entity types; the spike leaves it fully permissive. They live in the
spike folder rather than `graph/schema/` to avoid a merge conflict on files this branch
does not own — copy them across, don't import them.

**To DOC-10 / DOC-11 (ingestion).** Write `source_description` with
`encode_provenance()` (Finding 2), set `group_id` to the region, and set `reference_time`
to the document date so supersession has something to order by. `MetadataTag` should mirror
`mcp/provenance.Provenance`.

**To DOC-16 (graph DB).** The FalkorDB per-graph region model (Finding 1) is the main
input to a Neo4j-vs-FalkorDB reconsideration. Also note `redis<8.1.0` is now load-bearing.

**To DOC-23–28 (retrieval).** `mcp/handlers.py` already configures RRF hybrid search with
region scoping and bounded traversal via `center_node_uuid`. Tuning should start from
there rather than from a fresh wrapper in `retrieval/search.py`.
