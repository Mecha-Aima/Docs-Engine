# MCP Server Tool Contract

**Ticket:** DOC-29 (contract) / DOC-30 (server) / DOC-34 (provenance)
**Server name:** `knowledge-engine` · **Version:** 0.1.0
**Source of truth:** [`src/knowledge_engine/mcp/contract.py`](../src/knowledge_engine/mcp/contract.py)

The MCP SDK generates every tool's JSON Schema from the Python type annotations in
`contract.py` and `server.py`. That code is therefore the authoritative contract; this
document explains the reasoning behind it. Where the two disagree, the code is right and
this file is stale.

---

## 1. Design rules

These four rules explain most of the shapes below.

**1. Every fact-bearing result carries provenance.**
`FactResult`, `EntityResult`, and `EpisodeResult` all have a required `provenance` field.
There is no way to get a fact out of this server without also getting the document,
region, and lifecycle stage it came from. The system exists to answer *"does this feature
exist, and where is that written down"* (implementation plan §1, §2, §4); a tool that
returned bare text would quietly defeat that. There is a test that fails if a
`provenance` field is ever removed.

**2. Errors are returned, not raised.**
Every response model has an `error: ToolError | None`. Handlers catch everything at the
boundary and map it onto a small closed taxonomy. A calling agent that receives a
protocol-level exception gets an opaque string and usually gives up; one that receives
`{"error": {"code": "BACKEND_UNAVAILABLE", "retryable": true}}` can retry, or tell the
user something true.

**3. Empty is not an error.**
A search that matches nothing returns `results: []` with `error: null`. *"This feature is
not documented in your region"* is a real and useful answer. Collapsing it into an error
would make the cross-region case indistinguishable from a broken backend — which is the
exact confusion the product is meant to remove.

**4. `group_ids` is always plural and always optional.**
Omitted means every known region. Region-scoped and cross-region queries are then the same
call with a different argument rather than two divergent code paths.

---

## 2. Common types

### `ProvenanceEnvelope`

Attached to every fact, entity, and episode.

| Field | Type | Meaning |
|---|---|---|
| `available` | `bool` | `false` when the source episode's metadata could not be decoded |
| `episode_uuid` | `string \| null` | The ingested unit this came from |
| `region` | `string \| null` | Region code (the episode's `group_id`) |
| `citation` | `string \| null` | One-line human-readable source, e.g. `MY_GoLive_ADAS_Thresholds_v1.0.pdf · MY/GL · 4. Sensor Configuration > 4.2 Alert Thresholds · p.18 · 2025-03-14` |
| `record` | `Provenance \| null` | Full structured metadata when available |
| `raw_source_description` | `string \| null` | Unparsed fallback, populated when `available: false` |

`available: false` is deliberately visible rather than silently null. It means the episode
exists but its `source_description` was not written by this system's ingestion pipeline —
a partially-migrated graph, or content added by another tool. Agents should treat those
facts as lower-confidence and say so.

`provenance` is a **list** on `FactResult` and `EntityResult`. More than one entry means
the same fact was corroborated by several documents, possibly in different regions — which
is a signal worth surfacing to a user, not a duplicate to collapse.

### `Provenance` (the `record` field)

`source_document_id`, `source_filename`, `region`, `lifecycle_stage` (`GL` | `AGL`),
`section_path`, `page_start`, `page_end`, `content_type`, `document_date`,
`ingestion_timestamp`.

### `TemporalState`

| Field | Meaning |
|---|---|
| `valid_at` | When the fact became true |
| `invalid_at` | When it stopped being true — set when a later document supersedes it |
| `expired_at` | When Graphiti marked the edge as no longer current |
| `is_current` | `true` when neither `invalid_at` nor `expired_at` is set |

This is how GL → AGL supersession is exposed. Superseded facts are **filtered, never
deleted**; pass `include_superseded: true` to read history.

---

## 3. Error taxonomy

| Code | Retryable | Means | Caller should |
|---|---|---|---|
| `INVALID_ARGUMENT` | no | Deterministic caller error: `limit: 0`, unknown region code, empty query | Fix the arguments |
| `NOT_FOUND` | no | A directly-addressed object does not exist. Only for lookups by identity — never for a search that matched nothing | Report absence |
| `BACKEND_UNAVAILABLE` | **yes** | The graph database is unreachable or refused the query | Retry, then report an outage |
| `UPSTREAM_MODEL_ERROR` | **yes** | The LLM/embedding provider failed: auth, rate limit, timeout, malformed output | Retry; if it persists it is a credentials or quota problem |
| `INTERNAL_ERROR` | no | Unclassified. Logged server-side with a traceback | Report; do not retry blindly |

`BACKEND_UNAVAILABLE` and `UPSTREAM_MODEL_ERROR` are kept distinct because the fix is
completely different — one is the database, one is the API key. From a failing search
alone they look identical, which is why `graph_status` exists to tell them apart.

`ToolError.message` is safe to show a user. `ToolError.detail` carries the exception type
and message for debugging, and never a stack trace.

---

## 4. Tools

### `search_facts` — primary query tool

Hybrid BM25 + embedding + graph search over relationships.

| Argument | Type | Default | Notes |
|---|---|---|---|
| `query` | `string` | *required* | Non-empty |
| `group_ids` | `string[] \| null` | `null` | Regions to search. Omit for all |
| `limit` | `int` | `10` | Clamped to 50 |
| `center_node_uuid` | `string \| null` | `null` | Re-rank by graph proximity to this node |
| `include_superseded` | `bool` | `false` | Include facts a later document invalidated |

Returns `{ query, searched_group_ids, results: FactResult[], error }`.

`center_node_uuid` switches the reranker from reciprocal-rank fusion to node distance.
That is the "graph-bounded traversal" of implementation plan §6: results are re-ranked by
proximity to a known node instead of an open-ended walk, which keeps latency predictable
as the corpus grows.

### `search_entities`

Hybrid search over entity nodes — finds *the thing* rather than statements about it. Use
it to obtain a UUID for `get_entity` or `center_node_uuid`.

Arguments: `query`, `group_ids`, `limit`, `entity_labels` (filter to `Capability`,
`Product`, `Policy`, … once DOC-17's schema is in use).
Returns `{ query, searched_group_ids, results: EntityResult[], error }`.

Costs more than `search_facts`: entities have no inline episode list, so provenance is one
extra lookup per result. Prefer `search_facts` for "what do we know about X".

### `get_entity`

Fetch one entity by UUID with its attached relationships, newest first.

Arguments: `uuid` (required), `region`, `include_facts` (default `true`),
`include_superseded` (default `false`).
Returns `{ entity, facts: FactResult[], error }`. `NOT_FOUND` if no such entity.

Pass the `region` from the search result that produced the UUID. Without it the entity is
looked up across every known region, which costs one query per region (see §6).

### `list_episodes`

Audit view: what source material is actually in the graph.

Arguments: `group_ids`, `limit` (default `10`).
Returns `{ group_ids, results: EpisodeResult[], error }`.

**`limit` applies per region, not to the combined result.** A global cap would hide whole
regions behind whichever sorted first, defeating the purpose. Use this before concluding a
feature is undocumented — the honest answer may be that nothing has been ingested yet.

### `add_episode`

Ingest one unit of content, extracting entities and relationships.

| Argument | Type | Required |
|---|---|---|
| `content` | `string` | yes |
| `region` | `string` | yes |
| `lifecycle_stage` | `"GL" \| "AGL"` | yes |
| `source_document_id` | `string` | yes |
| `source_filename` | `string` | yes |
| `section_path` | `string` | no |
| `content_type` | `string` | no |
| `page_start` / `page_end` | `int \| null` | no |
| `document_date` | `datetime \| null` | no |

Returns `{ episode_uuid, entities_created, facts_created, entity_names, error }`.

Provenance is mandatory at the type level: the tool takes structured metadata rather than
a free-text source description, so there is no way to call it and end up with an
unattributable fact in the graph. `region` becomes the episode's `group_id`;
`document_date` becomes `valid_at` and therefore drives temporal supersession.

Slow — several seconds, because it makes LLM calls. It is the interactive-ingest path, not
the bulk one; batch ingestion belongs in DOC-11's pipeline.

### `delete_episode`

Retract one episode. Entities and facts other episodes also support are kept, so this
removes a bad document without collapsing the surrounding graph.

Arguments: `uuid`. Returns `{ episode_uuid, deleted, error }`.

### `graph_status`

Health probe. No LLM or embedding calls, which is the point: it distinguishes a database
outage from a model-provider outage, the two failure modes that look identical from a
failing search.

Returns `{ backend, connected, group_ids, episode_count, indices_ready, error }`.
`group_ids` lists only regions that actually contain data.

### `ingest_document`
Full document intake pipeline: submits a local file path (PDF, DOCX, XLSX, Markdown) for layout-aware parsing, structural segmentation, contextual blurb generation, and multi-region graph ingestion.
Arguments: `file_path` (required), `region`, `lifecycle_stage`, `force` (default `false`), `use_llm_blurbs` (default `true`).
Returns `{ source_document_id, file_path, episodes_created, extractable_episodes, skipped_episodes, region, lifecycle_stage, already_ingested, error }`.

### `delete_document`
Retracts an entire document and all its derived episodes from the graph, while preserving shared entities/facts supported by other active documents.
Arguments: `source_document_id` or `source_filename` (required), `region`.
Returns `{ source_document_id, episodes_deleted, deleted, error }`.

### `get_ingestion_status`
Checks processing and idempotency status for a document. Reports whether the file or document ID has already been ingested, its episode count, and regions.
Arguments: `file_path`, `source_document_id`.
Returns `{ file_path, source_document_id, file_hash, ingested, episode_count, regions, ingestion_timestamps, error }`.

### `get_entity_subgraph`
Extracts an N-hop neighborhood subgraph around a central entity to help agents reason over connected concepts, capabilities, or policies. Hop depth is bounded.
Arguments: `uuid` (required), `depth` (default `1`), `region`, `include_superseded` (default `false`).
Returns `{ center_entity_uuid, center_entity, depth, connected_entities, edges, error }`.

### `multi_query_search`
Executes multi-faceted enterprise search via query variations and HyDE decomposition, fusing multi-signal search results with Reciprocal Rank Fusion (RRF).
Arguments: `query` (required), `group_ids`, `limit` (default `10`), `include_superseded` (default `false`).
Returns `{ original_query, expanded_queries, searched_group_ids, results, error }`.

### `compare_documents`
Compares facts, policies, or specifications extracted from Document A vs Document B. Identifies common entities, unique facts, and potential conflicting statements.
Arguments: `doc_a_id` (required), `doc_b_id` (required), `topic`, `group_ids`.
Returns `{ doc_a_id, doc_b_id, topic, doc_a_facts, doc_b_facts, common_entities, conflicting_facts, diff_summary, error }`.

### `explore_topics`
Surfaces high-level semantic topic clusters across the graph generated by Graphiti's Leiden community detection algorithm.
Arguments: `group_ids`, `limit` (default `10`).
Returns `{ group_ids, communities, error }`.

### `trace_fact_history`
Audits the temporal evolution of relationships for an entity over time. Traces GL -> AGL supersession timeline and disputed facts across document revisions.
Arguments: `entity_uuid` (required), `relation_name`, `region`.
Returns `{ entity_uuid, entity_name, relation_name, history, error }`.


---

## 5. Not implemented: `check_feature_exists`

Implementation plan §7 specifies a `check_feature_exists(feature_description, region)`
tool. It is **out of scope for this ticket** and is not implemented.

The behaviour it describes is available today by calling `search_facts` twice — once with
`group_ids: [your_region]`, once without — and comparing. Since `group_ids` is optional and
omitting it already searches every region, the convenience tool is a wrapper rather than
new capability.

---

## 6. Behaviour worth knowing before you call this

Both of these were found by the Phase 0 spike; see
[`eval/extraction_spike/spike_results.md`](../eval/extraction_spike/spike_results.md).

**Regions are separate graphs on FalkorDB.** A `group_id` is not a property filter — it is
a distinct FalkorDB graph. Consequences the server already handles, but which shape the
contract:

- An omitted `group_ids` is expanded server-side to the full `KNOWN_REGIONS` list. It is
  never passed to Graphiti as `null`, because `null` would search one arbitrary graph
  rather than all of them.
- A cross-region search costs one query per region, and graphiti merges the per-region
  result sets. **`limit` is therefore per region, not a total** — in the search tools as
  well as in `list_episodes`. A `limit: 3` across four regions can return up to 12 facts.
  This is deliberate: capping the merged set would let one verbose region crowd the others
  out, which is precisely the cross-region blindness the product exists to fix.
- Regions in `KNOWN_REGIONS` with nothing ingested are skipped. Querying an empty graph
  fails on FalkorDB rather than returning nothing, so they are filtered out before the
  query is issued.

**Search needs an embedding provider; `graph_status` and `list_episodes` do not.** If
`LLM_API_KEY` is unset or wrong, the search tools return `UPSTREAM_MODEL_ERROR` while
`graph_status` and `list_episodes` keep working. That asymmetry is a useful diagnostic, not
a bug.

---

## 7. Running the server

```bash
docker compose -f infra/docker-compose.yml up -d falkordb
cp infra/.env.example .env      # then fill in LLM_API_KEY

uv run python -m knowledge_engine.mcp.server                      # stdio (default)
uv run python -m knowledge_engine.mcp.server --transport streamable-http --port 8000
```

Client configuration (stdio):

```json
{
  "mcpServers": {
    "knowledge-engine": {
      "command": "uv",
      "args": ["run", "python", "-m", "knowledge_engine.mcp.server"],
      "cwd": "/path/to/Docs-Engine"
    }
  }
}
```

On stdio transport, stdout is the protocol stream — all logging goes to stderr, and
nothing in the server may `print()` to stdout.
