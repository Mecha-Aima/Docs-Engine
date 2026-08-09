# Graph Namespacing (`group_id`) and Communities

## `group_id` — what it actually does

Every node and edge in Graphiti can carry a `group_id`. Nodes and edges sharing a `group_id` form an isolated, independently-queryable sub-graph within the same Graphiti instance/database. This is a real partition, not a soft filter — data in one `group_id` does not surface in another `group_id`'s search results unless you explicitly query across them yourself.

Good uses:
- **Multi-tenant isolation** — one namespace per customer/organization
- **Environment separation** — dev / staging / prod graphs coexisting in one database
- **Region or business-unit partitioning** — one namespace per region, when regions should be genuinely independently queryable and rarely joined

```python
await graphiti.add_episode(
    name="customer_interaction",
    episode_body="Customer Jane mentioned she loves our new SuperLight Wool Runners in Dark Grey.",
    source=EpisodeType.text,
    source_description="Customer feedback",
    reference_time=datetime.now(),
    group_id="customer_team",
)

# Scoped search
results = await graphiti.search(query="Wool Runners", group_id="product_catalog")

# Scoped node search with a recipe
from graphiti_core.search.search_config_recipes import NODE_HYBRID_SEARCH_RRF
node_search_config = NODE_HYBRID_SEARCH_RRF.model_copy(deep=True)
node_search_config.limit = 5
node_search_results = await graphiti._search(
    query="SuperLight Wool Runners", group_id="product_catalog", config=node_search_config,
)
```

## Manually adding fact triples with a namespace

When bypassing extraction and inserting a triple directly, source node, target node, and edge must all share the same `group_id` — Graphiti does not infer or reconcile a mismatch:

```python
from graphiti_core.nodes import EntityNode
from graphiti_core.edges import EntityEdge
import uuid
from datetime import datetime

namespace = "product_catalog"

source_node = EntityNode(uuid=str(uuid.uuid4()), name="SuperLight Wool Runners", group_id=namespace)
target_node = EntityNode(uuid=str(uuid.uuid4()), name="Sustainable Footwear", group_id=namespace)
edge = EntityEdge(
    group_id=namespace,
    source_node_uuid=source_node.uuid,
    target_node_uuid=target_node.uuid,
    created_at=datetime.now(),
    name="is_category_of",
    fact="SuperLight Wool Runners is a product in the Sustainable Footwear category",
)

await graphiti.add_triplet(source_node, edge, target_node)
```

## Cross-namespace queries are your responsibility

Graphiti has no "search across all namespaces" call. A question like "does this feature exist in *any* region's documentation" means: query the caller's `group_id` first, and if empty, fan out to the other known `group_id`s and merge/report results yourself.

```python
async def find_anywhere(graphiti, query: str, home_group: str, all_groups: list[str]):
    home_results = await graphiti.search(query, group_id=home_group)
    if home_results:
        return {"region": home_group, "results": home_results}
    for group in all_groups:
        if group == home_group:
            continue
        results = await graphiti.search(query, group_id=group)
        if results:
            return {"region": group, "results": results}
    return None
```

This exact pattern is the basis for a purpose-built retrieval tool (`check_feature_exists`-style) — see the `graphiti-retrieval` skill for wiring this into an MCP tool.

## Best practices

1. **Consistent naming** — pick a convention (`region_uk`, `tenant_<id>`) and stick to it; namespace strings are just strings, Graphiti won't validate them for you.
2. **Document your namespace structure somewhere outside the graph** — there's no built-in registry of "what group_ids exist."
3. **Granularity matters both ways.** Too many namespaces fragments data you'll want to query together (you end up fanning out constantly); too few defeats the point of isolating tenants/regions in the first place. Partition at the level where cross-partition queries are genuinely the *exception*, not the common case.
4. **Never use `group_id` for something that should stay queryable within one search** — lifecycle stage, category, and status are properties, not partitions, precisely because you usually want to search across all of them at once.

## Communities

`await graphiti.build_communities()` runs the Leiden algorithm over the current graph, clustering strongly-connected entities into `CommunityNode` objects. Each community gets an LLM-generated summary that rolls up the summaries of its member entities — useful for "give me the big picture on X" queries that shouldn't require reading every individual fact.

- **Incremental updates:** pass `update_communities=True` to `add_episode` and new nodes get assigned to whichever community is most represented among their surrounding nodes (inspired by label-propagation). This keeps communities roughly current between rebuilds.
- **Rebuilding:** calling `build_communities()` again **removes all existing communities and rebuilds from scratch.** Incremental updates drift over time — plan a periodic full rebuild (e.g. after each ingestion batch, or nightly) rather than relying on incremental updates indefinitely.
- Communities are scoped by whatever `group_id` filtering you apply when building them — a community-detection pass over one namespace won't merge entities from another.
