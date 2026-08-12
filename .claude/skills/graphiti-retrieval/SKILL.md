---
name: graphiti-retrieval
description: 'Query a Graphiti (graphiti-core) knowledge graph and expose it to AI agents. Use this whenever the user is tuning search/retrieval quality, choosing between hybrid search, node-distance reranking, RRF/MMR/cross-encoder reranking, or search recipes, building a purpose-built retrieval tool on top of Graphiti (e.g. "does this feature exist anywhere in our docs"), or setting up, configuring, or extending the Graphiti MCP server so Claude/Cursor/another agent can query the graph — even if they just say "search", "retrieval", or "MCP server" in a Graphiti or knowledge-graph context. Covers the full retrieval surface: graphiti.search(), the 15 search recipes, SearchFilters, and the MCP server''s tools and configuration.'
---

# Graphiti — Retrieval and MCP Exposure

This skill covers **getting information back out** of a Graphiti graph: hybrid search, reranking strategies, custom retrieval tools, and exposing the graph to agents over MCP. It's one of three companion skills — pair it with `graphiti-knowledge-graph` for how the graph is structured and `graphiti-contextual-mapping` for how data gets into it. Retrieval quality is capped by extraction quality — tune this only once the graph itself is trustworthy (see `graphiti-contextual-mapping`'s validation checkpoint).

## Setup recap

```python
from graphiti_core import Graphiti
graphiti = Graphiti("bolt://localhost:7687", "neo4j", "password")
```
This skill assumes a populated graph. Retrieval is genuinely "not a separate system to build" — it's Graphiti's built-in hybrid search, configured and tuned. You are not implementing BM25 or an embedding index yourself.

## The two calls that cover most cases

**Hybrid search** — semantic similarity + BM25 keyword retrieval, fused with Reciprocal Rank Fusion:

```python
results = await graphiti.search("Who was the California Attorney General?")
for r in results:
    print(r.fact, r.valid_at, r.invalid_at)   # results are EntityEdge objects
```

Lexical (BM25) matching matters more than it might seem here — LLM-based semantic matching is measurably weaker on proper nouns, part numbers, and alphanumeric codes than on natural language, which is exactly the kind of token that fills technical/enterprise documentation. Don't assume semantic search alone is "close enough"; the hybrid fusion is doing real work, not redundant work.

**Node-distance reranking** — same hybrid search, but reprioritized by graph proximity to a specific entity:

```python
center_node_uuid = results[0].source_node_uuid   # e.g. the top result's source entity
reranked = await graphiti.search(query, center_node_uuid=center_node_uuid)
```

This is the difference between a broad retrieval of everything related to a topic and a focused retrieval of what's relevant to *one specific entity* — use it once you already know which entity the question is really about (e.g. from a prior turn, or from the first, unscoped search result).

## Going lower-level: `_search()` and recipes

`graphiti.search()` covers most needs, but it only returns edges. For node search, community search, or fine control over reranking, use the lower-level `graphiti._search(query, config=SearchConfig(...))`. `SearchConfig` is genuinely fiddly to hand-construct, so Graphiti ships 15 prebuilt recipes in `search_config_recipes.py` — start from a recipe and modify it rather than building `SearchConfig` from scratch:

```python
from graphiti_core.search.search_config_recipes import NODE_HYBRID_SEARCH_RRF

node_search_config = NODE_HYBRID_SEARCH_RRF.model_copy(deep=True)  # always copy before mutating — recipes are shared objects
node_search_config.limit = 5

node_results = await graphiti._search(query="California Governor", config=node_search_config)
for node in node_results.nodes:
    print(node.name, node.summary, node.labels, node.attributes)
```

Full recipe table (all 15), reranking-approach details (RRF vs MMR vs cross-encoder, and which cross-encoder clients Graphiti ships), and `SearchFilters` for type-scoped search are in `references/search-recipes.md`. The short version: reach for **RRF** as your default (balances relevance signals, no extra model call), **MMR** when result diversity matters more than raw relevance ranking (avoiding five near-duplicate facts), and a **cross-encoder** when you have latency/cost budget for the most accurate ranking and it's worth an extra model call per query.

## Scoping by partition and type

```python
# Within one group_id (region/tenant/environment)
results = await graphiti.search(query, group_id="region_uk")

# Within specific entity/edge types
from graphiti_core.search.search_filters import SearchFilters
results = await graphiti.search_(query, search_filter=SearchFilters(edge_types=["Employment"]))
```

There is no single "search everywhere" call across `group_id`s — see the fan-out pattern below and in `graphiti-knowledge-graph/references/namespacing-and-communities.md`.

## Building a purpose-built retrieval tool

Generic search calls compose into a chain an agent has to get right every time. When there's a specific, high-value query pattern your users actually ask, build a dedicated tool around it rather than leaving the composition to whoever's calling the graph. The canonical example: "does this feature exist *anywhere*, even outside my region/team's usual scope" — a search that should transparently fan out across partitions and say where it found something, instead of just returning empty and letting the caller guess whether to try elsewhere.

```python
async def check_feature_exists(graphiti, feature_description: str, region: str | None = None):
    """Search the caller's region first; if empty, fan out to all other known regions."""
    if region:
        local = await graphiti.search(feature_description, group_id=f"region_{region}")
        if local:
            return {"found_in": region, "results": local}
    for other_region in ALL_REGIONS:
        if other_region == region:
            continue
        results = await graphiti.search(feature_description, group_id=f"region_{other_region}")
        if results:
            return {"found_in": other_region, "results": results, "note": f"Not found in {region}, but documented in {other_region}"}
    return {"found_in": None, "results": []}
```

This is the direct answer to "a support agent in one region asks about a feature and the honest answer is scattered across a different region's paperwork" — it deserves to be purpose-built rather than left to an agent chaining several generic search calls correctly every single time. Full pattern (including how to expose this as an MCP tool alongside Graphiti's built-ins) is in `references/custom-tools.md`.

## The MCP server

Graphiti ships a ready-to-run MCP server (`mcp_server/` in the repo) exposing episode management, search, and entity lookup as MCP tools — you extend it rather than building an MCP server from scratch.

```bash
git clone https://github.com/getzep/graphiti.git && cd graphiti/mcp_server
docker compose up   # FalkorDB + MCP server in one container, http://localhost:8000/mcp/
```

**Built-in tools:** `add_memory`, `add_triplet`, `search_nodes`, `search_memory_facts`, `summarize_saga`, `build_communities`, `get_episode_entities`, `delete_entity_edge`, `delete_episode`, `get_entity_edge`, `get_episodes`, `clear_graph`, `get_status`.

**Configuration precedence:** CLI args → environment variables → `config.yaml`. Custom entity types, edge types, and `edge_type_map` for the MCP server specifically are configured under the `graphiti` section of `config.yaml` (`entity_types`, `edge_types`, `edge_type_map` keys) — not passed per-call the way they are in direct `graphiti-core` usage, since the MCP server owns the `add_episode` call internally.

`--group-id` at server startup sets the namespace for that server instance (defaults to `"main"` if unset) — for a multi-region setup, this typically means running one MCP server instance per region/partition, or building the region-fan-out as a custom tool (above) rather than relying on the server's single default namespace.

Full setup (Claude Desktop / Cursor / VS Code client configs, Docker deployment options, `SEMAPHORE_LIMIT` tuning by provider, and how to add a custom tool like `check_feature_exists` to the server) is in `references/mcp-server.md`.

## Common mistakes

- **Tuning retrieval before the graph itself is trustworthy.** Poor ranking of a thorough, correctly-extracted graph is a retrieval problem worth tuning; poor ranking of a badly-extracted graph is an ingestion problem wearing a retrieval costume — fix extraction first (`graphiti-contextual-mapping`).
- **Relying on semantic search alone for IDs, part numbers, and codes.** This is specifically what BM25/lexical search exists to catch — hybrid search isn't redundant, it's covering a real gap in embedding-based matching.
- **Mutating a shared `SearchConfig` recipe without `model_copy(deep=True)` first.** Recipes are shared module-level objects; mutating one in place can bleed into other code paths using the same import.
- **Assuming a bigger graph retrieves better.** Extraction completeness and retrieval/ranking quality are separate axes — test them separately. A thorough graph with poorly tuned retrieval will still answer badly.
- **Leaving multi-partition fan-out to the calling agent.** If a cross-partition question is a real, recurring use case, build the fan-out into a dedicated tool (above) instead of hoping every caller chains the right sequence of scoped searches.

## Reference files

- `references/search-recipes.md` — all 15 `search_config_recipes`, `SearchConfig` structure, reranking approaches (RRF/MMR/cross-encoder) and available cross-encoder clients, `SearchFilters` in full
- `references/mcp-server.md` — full MCP server setup, config.yaml reference, client integration (Claude Desktop, Cursor, VS Code), Docker deployment, concurrency tuning
- `references/custom-tools.md` — patterns for building and exposing purpose-built retrieval tools (like `check_feature_exists`) both as plain functions and as additional MCP server tools
