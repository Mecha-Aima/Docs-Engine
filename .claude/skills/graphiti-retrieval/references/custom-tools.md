# Building Purpose-Built Retrieval Tools

## Why bother, when generic search already works

Graphiti's built-in search (direct calls or the MCP server's `search_nodes`/`search_memory_facts`) covers ad-hoc queries fine. The case for a dedicated tool is when there's a **specific, recurring, high-value query shape** that requires composing several generic calls correctly, every time, and getting it wrong produces a misleading answer rather than an obviously-broken one. The clearest example: "does this exist *anywhere*, not just in my usual scope" — a query that needs to try the local partition, then transparently fan out to others, then report *where* it found something (or that it didn't). Leaving that composition to whichever agent happens to be calling the graph means it'll be done inconsistently — sometimes fanned out correctly, sometimes not, with no way to tell from the response which happened.

## Pattern 1 — a plain async function, used directly or wrapped

This is the right level for "I'm writing application code that uses `graphiti-core` directly" — no MCP involved yet:

```python
async def check_feature_exists(
    graphiti,
    feature_description: str,
    home_partition: str | None,
    all_partitions: list[str],
) -> dict:
    """Hybrid-search the caller's partition first; if empty, fan out to the rest
    and report which partition (if any) had it."""
    if home_partition:
        local_results = await graphiti.search(feature_description, group_id=home_partition)
        if local_results:
            return {"found_in": home_partition, "results": local_results, "cross_partition": False}

    for partition in all_partitions:
        if partition == home_partition:
            continue
        results = await graphiti.search(feature_description, group_id=partition)
        if results:
            return {
                "found_in": partition,
                "results": results,
                "cross_partition": True,
                "note": f"Not found in {home_partition or 'the default scope'}, but documented in {partition}.",
            }

    return {"found_in": None, "results": [], "cross_partition": False}
```

Keep the partition list (`all_partitions`) as explicit application config — Graphiti doesn't expose a "list all `group_id`s currently in use" call, so you need to track which partitions exist yourself (e.g. as you provision regions/tenants).

## Pattern 2 — adding a tool to the MCP server

The Graphiti MCP server is built on **FastMCP** (`from mcp.server.fastmcp import FastMCP`), which registers tools via a decorator on an `FastMCP` app instance — the standard FastMCP pattern is:

```python
@mcp.tool()
async def check_feature_exists(feature_description: str, region: str | None = None) -> dict:
    """Check whether a feature is documented anywhere in the company, not just the caller's region.
    Searches the caller's region first; if nothing is found, searches all other known regions
    and reports where the feature was found, if anywhere."""
    # reuse the graphiti client / partition list the server already has configured
    ...
    return {"found_in": ..., "results": ..., "note": ...}
```

Before writing this against a specific Graphiti release, open `mcp_server/src/graphiti_mcp_server.py` in your checked-out copy of the repo and confirm the current patterns for: how the server's `FastMCP` app instance and configured `Graphiti` client are accessed from a new tool function, and how existing tools shape their return values (the server defines typed response models — `FactSearchResponse`, `NodeSearchResponse`, etc. — in `models/response_types.py` as of recent versions; match your new tool's return shape to the existing convention rather than inventing a new one). This file and its surrounding module structure are the kind of implementation detail that shifts between releases faster than the documented tool list does — verify against source rather than assuming a specific internal API surface is stable.

**Practical checklist for a new server tool:**
1. Give it a docstring that reads like an instruction to an agent deciding whether to call it — this is what an MCP client sees as the tool description.
2. Return structured, typed data (matching the server's existing response-model conventions) rather than a loose dict, so client-side handling stays consistent with the built-in tools.
3. If the tool needs to know about partitions/regions beyond the server's own `--group-id`, make that configuration explicit (env var, config.yaml section) rather than hardcoding a partition list in the tool function.
4. Test it the same way you'd test any MCP tool: call it directly through an MCP client, not just by importing and invoking the underlying function — the MCP transport layer (serialization, error handling) is part of what you're shipping.

## When *not* to build a custom tool

If the query pattern is genuinely one-off or exploratory, composing generic `search_nodes`/`search_memory_facts` calls (or `graphiti.search()` directly) is the right level — building a dedicated tool for something that isn't recurring just adds a maintenance surface for no real benefit. The signal to build one is a query shape you (or the agents using your graph) actually repeat, not "this seems like it deserves its own tool."
