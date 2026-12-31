"""
mcp/handlers.py  —  DOC-30 / DOC-34
=====================================
The query handlers behind the MCP tools.

Every handler is a plain async function taking a Graphiti client and
returning a model from `contract.py`. Nothing here imports the MCP SDK.
That separation is deliberate: `server.py` is thin transport glue, and the
interesting logic — provenance hydration, region scoping, error mapping —
is testable by calling these functions directly with a fake client, with no
MCP session, no stdio pipes, and no event loop plumbing.

The provenance join
-------------------
Graphiti's search returns `EntityEdge` / `EntityNode` objects. Neither
carries source metadata inline:

  - `EntityEdge.episodes` is a list of episode UUIDs.
  - `EntityNode` has no episode back-reference at all; the link lives in
    the graph as (:Episodic)-[:MENTIONS]->(:Entity), reachable via
    `EpisodicNode.get_by_entity_node_uuid()`.

So "return the fact with its provenance" is a second hop: collect the
episode UUIDs across all hits, fetch those episodes in one batch, decode
each one's `source_description`, and attach. Batching matters — the naive
per-result fetch is one round trip per hit, which is the difference between
one query and fifty on a 50-result search.

Region routing on FalkorDB — the reason for `_driver_for_region`
------------------------------------------------------------------
Found during the Phase 0 spike, and it changes how this layer must be
written. On FalkorDB, a Graphiti `group_id` is **not** a property filter
inside one graph — it is a *separate FalkorDB graph*. `graphiti_core`'s
`@handle_multiple_group_ids` decorator clones the driver onto the graph
named after each group_id and merges the results.

Two consequences this module has to defend against:

1. `search_(group_ids=None)` does NOT mean "all regions". It means "the
   graph the driver currently points at". Everything ingested under a
   region group_id is invisible to it. So an omitted region filter is
   expanded here to the full known-region list; it is never passed through
   as None.

2. `Graphiti.add_episode()` reassigns `self.driver` and
   `self.clients.driver` in place when `group_id` differs from the current
   database (graphiti.py, ~line 1080). On a long-lived server with one
   shared client, that means the "current" database is whichever region was
   written last. Any direct node/edge lookup that uses `graphiti.driver`
   unqualified is therefore reading from an arbitrary region. Every direct
   lookup below goes through `_driver_for_region()` instead.

Neo4j does not behave this way — there, group_id is a real property filter
on a single database. `_driver_for_region` is a no-op on that backend.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from contextlib import suppress
from datetime import UTC, datetime
from typing import Any

from knowledge_engine.mcp.contract import (
    AddEpisodeResponse,
    CommunityCluster,
    CompareDocumentsResponse,
    DeleteDocumentResponse,
    DeleteEpisodeResponse,
    EntityResult,
    EpisodeResult,
    ErrorCode,
    ExploreTopicsResponse,
    FactHistoryEntry,
    FactResult,
    GetEntityResponse,
    GetEntitySubgraphResponse,
    GetIngestionStatusResponse,
    GraphStatusResponse,
    IngestDocumentResponse,
    ListEpisodesResponse,
    MultiQuerySearchResponse,
    ProvenanceEnvelope,
    SearchEntitiesResponse,
    SearchFactsResponse,
    TemporalState,
    ToolError,
    TraceFactHistoryResponse,
    make_error,
)
from knowledge_engine.mcp.provenance import Provenance, decode_provenance, encode_provenance

logger = logging.getLogger(__name__)

DEFAULT_LIMIT = 10
MAX_LIMIT = 50


# ---------------------------------------------------------------------------
# Error mapping
# ---------------------------------------------------------------------------


class InvalidArgument(ValueError):
    """Raised by validation helpers; mapped to ErrorCode.INVALID_ARGUMENT."""


def log_failure(tool: str, exc: BaseException) -> None:
    """
    Log a handler failure at a level that matches what it is.

    A rejected argument is a normal outcome of validating caller input, not an
    incident. Emitting a full traceback for it trains readers to ignore
    tracebacks in this log, which is exactly when a real one gets missed.
    """
    if isinstance(exc, InvalidArgument):
        logger.info("%s rejected an argument: %s", tool, exc)
    else:
        logger.exception("%s failed", tool)


def classify_exception(exc: BaseException) -> ToolError:
    """
    Map an arbitrary exception onto the contract's error taxonomy.

    Matching is by exception class *name* and message text rather than by
    importing every provider's exception hierarchy. Importing them would
    make `anthropic`, `openai`, `redis`, and `neo4j` hard dependencies of
    the error path, and those hierarchies churn between minor versions —
    a rename would turn a clean BACKEND_UNAVAILABLE into INTERNAL_ERROR
    silently. Name matching degrades to INTERNAL_ERROR instead, which is
    the honest fallback.
    """
    if isinstance(exc, InvalidArgument):
        return make_error(ErrorCode.INVALID_ARGUMENT, str(exc))

    name = type(exc).__name__
    text = f"{name}: {exc}".lower()

    backend_markers = (
        "connectionerror",
        "connectionrefused",
        "servicedown",
        "serviceunavailable",
        "sessionexpired",
        "timeouterror",
        "redis",
        "neo4j",
        "falkor",
        "bolt",
    )
    if any(marker in text for marker in backend_markers):
        return make_error(
            ErrorCode.BACKEND_UNAVAILABLE,
            "The graph database is unreachable or refused the query.",
            detail=f"{name}: {exc}",
        )

    model_markers = (
        "ratelimit",
        "authentication",
        "permissiondenied",
        "apiconnection",
        "apistatus",
        "apierror",
        "openai",
        "anthropic",
        "invalid api key",
        "insufficient_quota",
        "model",
    )
    if any(marker in text for marker in model_markers):
        return make_error(
            ErrorCode.UPSTREAM_MODEL_ERROR,
            "The LLM or embedding provider rejected the request.",
            detail=f"{name}: {exc}",
        )

    return make_error(
        ErrorCode.INTERNAL_ERROR,
        "The knowledge engine hit an unexpected error.",
        detail=f"{name}: {exc}",
    )


# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------


def normalise_limit(limit: int | None) -> int:
    if limit is None:
        return DEFAULT_LIMIT
    if limit < 1:
        raise InvalidArgument(f"limit must be >= 1, got {limit}")
    # Clamp rather than reject: an agent asking for 500 wants "as many as
    # you can", and failing the call teaches it nothing useful.
    return min(limit, MAX_LIMIT)


def normalise_group_ids(
    group_ids: Sequence[str] | None, known_regions: Sequence[str] | None = None
) -> list[str] | None:
    """
    Normalise the region filter. None/empty means "search every region".

    Unknown region codes are rejected rather than silently returning zero
    results: for a cross-region tool, "no results" and "you typo'd the
    region" must not look the same to the calling agent.
    """
    if not group_ids:
        return None

    cleaned = [g.strip() for g in group_ids if g and g.strip()]
    if not cleaned:
        return None

    if known_regions:
        allowed = {r.upper() for r in known_regions}
        unknown = [g for g in cleaned if g.upper() not in allowed]
        if unknown:
            raise InvalidArgument(
                f"Unknown region code(s): {', '.join(unknown)}. "
                f"Known regions: {', '.join(sorted(allowed))}."
            )
    return cleaned


def resolve_search_scope(
    group_ids: Sequence[str] | None, known_regions: Sequence[str] | None
) -> list[str]:
    """
    Turn an optional region filter into the explicit list to search.

    Always returns a concrete list, never None. See the module docstring:
    on FalkorDB, passing `group_ids=None` to Graphiti searches a single
    arbitrary graph rather than all of them, so "omitted means everywhere"
    has to be expanded here rather than delegated.
    """
    explicit = normalise_group_ids(group_ids, known_regions)
    if explicit is not None:
        return explicit

    if not known_regions:
        raise InvalidArgument(
            "No regions to search: group_ids was omitted and KNOWN_REGIONS is not "
            "configured. Set KNOWN_REGIONS in .env, or pass group_ids explicitly."
        )
    return list(known_regions)


async def prune_to_populated_regions(graphiti: Any, regions: Sequence[str]) -> list[str]:
    """
    Drop regions that have no graph yet, preserving order.

    A configured-but-never-ingested region is not a hypothetical: KNOWN_REGIONS
    lists every market the company operates in, and ingestion starts with one.
    On FalkorDB that combination is fatal rather than merely empty, because
    graphiti issues all reads with `routing_='r'`, i.e. `GRAPH.RO_QUERY`, and a
    read-only query cannot create the graph key it is missing:

        ResponseError: Invalid graph operation on empty key

    Depending on where in the pipeline that lands it surfaces either as that
    ResponseError or as `ConnectionError: Connection closed by server`, and
    because the connection is shared it can take neighbouring queries with it.
    One empty region would therefore break every cross-region search — the
    single most important query the product makes.

    A `GRAPH.LIST` membership test is not a sufficient predicate: a region
    that has had indices built but no episode written appears in the list and
    still fails the real query. The probe below asks the question that
    actually matters — does this region contain any episode — with a query
    simple enough to be safe on a graph in any state.

    It deliberately does NOT reuse the real query shape. On FalkorDB 8.6.3 the
    `EpisodicNode.get_by_group_ids` query segfaults the *server* against
    certain graphs (see spike_results.md, "Open defect"); a probe that
    reproduced the crash to detect it would be worse than the disease.

    Checked per call rather than cached: a region becomes queryable the moment
    it is first written, and a stale cache would leave newly-ingested regions
    invisible — much worse than one sub-millisecond round trip per region.
    """
    driver = graphiti.driver
    if not _is_falkordb(driver):
        return list(regions)

    populated: list[str] = []
    skipped: list[str] = []
    for region in regions:
        try:
            probe_driver = await _driver_for_region(graphiti, region)
            records, _, _ = await probe_driver.execute_query(
                "MATCH (e:Episodic) RETURN count(e) AS n"
            )
            has_data = bool(records) and (records[0].get("n") or 0) > 0
        except Exception:  # noqa: BLE001 — unreadable means "nothing here yet"
            logger.debug("Probe failed for region %s", region, exc_info=True)
            has_data = False

        (populated if has_data else skipped).append(region)

    if skipped:
        logger.info("Skipping regions with no ingested episodes: %s", ", ".join(skipped))
    return populated


def _is_falkordb(driver: Any) -> bool:
    try:
        from graphiti_core.driver.driver import GraphProvider
    except ImportError:  # pragma: no cover - graphiti always provides this
        return False
    return getattr(driver, "provider", None) is GraphProvider.FALKORDB


async def _driver_for_region(graphiti: Any, region: str | None) -> Any:
    """
    Return the driver bound to `region`'s graph, creating it at most once.

    A no-op on every backend except FalkorDB, where each group_id is its own
    graph and the shared driver's current binding is whatever was written
    last (see the module docstring).

    The caching and the `_init_task` await are both load-bearing, not
    optimisations. `FalkorDriver.clone()` does not return a lightweight view:
    it constructs a whole new `FalkorDriver`, and that constructor schedules
    `build_indices_and_constraints()` as a background task whenever an event
    loop is running. So calling `clone()` once per region per request fires
    ~40 concurrent CREATE INDEX statements per region down the one shared
    Redis connection. Observed result with four known regions:

        ERROR graphiti_core.driver.falkordb_driver: Error executing FalkorDB
        query: Connection closed by server.  CREATE INDEX FOR (n:Entity) ...

    Caching means one clone (and one index build) per region for the life of
    the client; awaiting `_init_task` means that build finishes before the
    clone is used to read.
    """
    driver = graphiti.driver
    if not region or not _is_falkordb(driver):
        return driver

    if getattr(driver, "_database", None) == region:
        return driver

    cache: dict[str, Any] = graphiti.__dict__.setdefault("_ke_region_drivers", {})
    cached = cache.get(region)
    if cached is not None:
        return cached

    clone = driver.clone(database=region)
    cache[region] = clone

    init_task = getattr(clone, "_init_task", None)
    if init_task is not None:
        with suppress(Exception):
            await init_task
    return clone


async def _remove_episode(graphiti: Any, uuid: str, region: str | None) -> None:
    """
    `Graphiti.remove_episode` scoped to the episode's own region graph.

    `remove_episode` reads and deletes through `graphiti.driver`, which on
    FalkorDB is bound to whichever region was written last (module docstring),
    so for any other region it raises NotFound and nothing is deleted. This
    repeats its steps against the region's driver instead of rebinding the
    shared client.
    """
    driver = await _driver_for_region(graphiti, region)
    if driver is graphiti.driver:
        await graphiti.remove_episode(uuid)
        return

    from graphiti_core.edges import Edge, EntityEdge
    from graphiti_core.nodes import EpisodicNode, Node
    from graphiti_core.search.search_utils import get_mentioned_nodes

    episode = await EpisodicNode.get_by_uuid(driver, uuid)
    edges = await EntityEdge.get_by_uuids(driver, episode.entity_edges)
    edge_uuids = [e.uuid for e in edges if e.episodes and e.episodes[0] == episode.uuid]
    node_uuids = []
    for node in await get_mentioned_nodes(driver, [episode]):
        records, _, _ = await driver.execute_query(
            "MATCH (e:Episodic)-[:MENTIONS]->(n:Entity {uuid: $uuid}) RETURN count(*) AS episode_count",
            uuid=node.uuid,
            routing_="r",
        )
        if any(r["episode_count"] == 1 for r in records):
            node_uuids.append(node.uuid)
    await Edge.delete_by_uuids(driver, edge_uuids)
    await Node.delete_by_uuids(driver, node_uuids)
    await episode.delete(driver)


async def _find_episode_region(
    graphiti: Any, uuid: str, known_regions: Sequence[str] | None
) -> str | None:
    """On FalkorDB, return the region graph that holds episode `uuid` (None if not found)."""
    if not known_regions or not _is_falkordb(graphiti.driver):
        return None
    from graphiti_core.nodes import EpisodicNode

    for region in await prune_to_populated_regions(graphiti, known_regions):
        driver = await _driver_for_region(graphiti, region)
        with suppress(Exception):
            await EpisodicNode.get_by_uuid(driver, uuid)
            return region
    return None


# ---------------------------------------------------------------------------
# Provenance hydration
# ---------------------------------------------------------------------------


def _envelope_from_episode(episode: Any) -> ProvenanceEnvelope:
    """Build a ProvenanceEnvelope from an EpisodicNode."""
    record = decode_provenance(getattr(episode, "source_description", None))
    if record is None:
        return ProvenanceEnvelope(
            available=False,
            episode_uuid=getattr(episode, "uuid", None),
            region=getattr(episode, "group_id", None),
            raw_source_description=getattr(episode, "source_description", None),
        )
    return ProvenanceEnvelope(
        available=True,
        episode_uuid=getattr(episode, "uuid", None),
        region=record.region,
        citation=record.citation(),
        record=record,
    )


def _missing_episode_envelope(episode_uuid: str) -> ProvenanceEnvelope:
    """
    Placeholder for an episode UUID referenced by an edge that no longer
    resolves — e.g. the episode was deleted while its extracted facts were
    left in place. Returning nothing here would make the fact look like it
    had no source at all, which is worse than saying so.
    """
    return ProvenanceEnvelope(
        available=False,
        episode_uuid=episode_uuid,
        raw_source_description="<source episode not found in graph>",
    )


async def _fetch_episodes_by_uuid(
    graphiti: Any, uuids_by_region: dict[str | None, list[str]]
) -> dict[str, Any]:
    """
    Batch-fetch episodes and index them by UUID.

    Grouped by region because an episode only exists in its own region's
    graph on FalkorDB — one batched query per region, not one per result.
    """
    from graphiti_core.nodes import EpisodicNode

    found: dict[str, Any] = {}
    for region, uuids in uuids_by_region.items():
        unique = list(dict.fromkeys(u for u in uuids if u))
        if not unique:
            continue
        driver = await _driver_for_region(graphiti, region)
        try:
            episodes = await EpisodicNode.get_by_uuids(driver, unique)
        except Exception:  # noqa: BLE001 — provenance must not fail the whole query
            logger.warning("Episode fetch failed for region %s", region, exc_info=True)
            continue
        for episode in episodes:
            found[episode.uuid] = episode
    return found


def _temporal_state(edge: Any) -> TemporalState:
    invalid_at = getattr(edge, "invalid_at", None)
    expired_at = getattr(edge, "expired_at", None)
    return TemporalState(
        valid_at=getattr(edge, "valid_at", None),
        invalid_at=invalid_at,
        expired_at=expired_at,
        is_current=invalid_at is None and expired_at is None,
    )


def _fact_from_edge(edge: Any, episodes_by_uuid: dict[str, Any]) -> FactResult:
    episode_uuids = list(getattr(edge, "episodes", None) or [])
    provenance = [
        _envelope_from_episode(episodes_by_uuid[uuid])
        if uuid in episodes_by_uuid
        else _missing_episode_envelope(uuid)
        for uuid in episode_uuids
    ]
    return FactResult(
        uuid=edge.uuid,
        fact=getattr(edge, "fact", ""),
        relation_name=getattr(edge, "name", ""),
        source_node_uuid=edge.source_node_uuid,
        target_node_uuid=edge.target_node_uuid,
        group_id=getattr(edge, "group_id", ""),
        temporal=_temporal_state(edge),
        attributes=dict(getattr(edge, "attributes", None) or {}),
        provenance=provenance,
    )


async def _hydrate_facts(graphiti: Any, edges: Sequence[Any]) -> list[FactResult]:
    """Attach provenance to a batch of edges, one episode fetch per region."""
    uuids_by_region: dict[str | None, list[str]] = {}
    for edge in edges:
        region = getattr(edge, "group_id", None)
        uuids_by_region.setdefault(region, []).extend(getattr(edge, "episodes", None) or [])

    episodes_by_uuid = await _fetch_episodes_by_uuid(graphiti, uuids_by_region)
    return [_fact_from_edge(edge, episodes_by_uuid) for edge in edges]


async def _hydrate_entities(graphiti: Any, nodes: Sequence[Any]) -> list[EntityResult]:
    """
    Attach provenance to entity nodes.

    Unlike edges, entities have no inline episode list, so this is one
    lookup per node via the MENTIONS edge. Entity result sets are bounded by
    MAX_LIMIT, so the cost is bounded too — but this is the reason
    `search_facts` is the cheaper of the two search tools and should be the
    default for "what do we know about X".
    """
    from graphiti_core.nodes import EpisodicNode

    results: list[EntityResult] = []
    for node in nodes:
        try:
            driver = await _driver_for_region(graphiti, getattr(node, "group_id", None))
            episodes = await EpisodicNode.get_by_entity_node_uuid(driver, node.uuid)
        except Exception:  # noqa: BLE001 — provenance must not fail the whole query
            logger.warning("Provenance lookup failed for entity %s", node.uuid, exc_info=True)
            episodes = []

        results.append(
            EntityResult(
                uuid=node.uuid,
                name=getattr(node, "name", ""),
                summary=getattr(node, "summary", "") or "",
                labels=list(getattr(node, "labels", None) or []),
                group_id=getattr(node, "group_id", ""),
                attributes=dict(getattr(node, "attributes", None) or {}),
                created_at=getattr(node, "created_at", None),
                provenance=[_envelope_from_episode(ep) for ep in episodes],
            )
        )
    return results


def _episode_result(episode: Any) -> EpisodeResult:
    source = getattr(episode, "source", None)
    return EpisodeResult(
        uuid=episode.uuid,
        name=getattr(episode, "name", ""),
        group_id=getattr(episode, "group_id", ""),
        source=getattr(source, "value", str(source)) if source is not None else "",
        content=getattr(episode, "content", ""),
        valid_at=getattr(episode, "valid_at", None),
        created_at=getattr(episode, "created_at", None),
        entity_edge_uuids=list(getattr(episode, "entity_edges", None) or []),
        provenance=_envelope_from_episode(episode),
    )


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------


async def search_facts(
    graphiti: Any,
    query: str,
    group_ids: Sequence[str] | None = None,
    limit: int | None = None,
    center_node_uuid: str | None = None,
    include_superseded: bool = False,
    known_regions: Sequence[str] | None = None,
) -> SearchFactsResponse:
    """
    Hybrid (BM25 + embedding + graph) search over relationships.

    `center_node_uuid` switches the reranker from reciprocal-rank fusion to
    node-distance, which is the "graph-bounded traversal" of implementation
    plan §6: results are re-ranked by proximity to a known node instead of
    an open-ended graph walk.

    `include_superseded=False` (the default) hides facts an AGL document has
    already invalidated. Setting it True is how you answer "what did the GL
    doc originally say?" — the history is never deleted, only filtered.
    """
    if not query or not query.strip():
        return SearchFactsResponse(
            query=query,
            error=make_error(ErrorCode.INVALID_ARGUMENT, "query must be a non-empty string"),
        )

    try:
        resolved_limit = normalise_limit(limit)
        requested_groups = resolve_search_scope(group_ids, known_regions)
        resolved_groups = await prune_to_populated_regions(graphiti, requested_groups)
        if not resolved_groups:
            # Nothing ingested for any requested region. Genuinely empty, not
            # an error — "not documented here" is a real answer (§1).
            return SearchFactsResponse(query=query, searched_group_ids=requested_groups)

        from graphiti_core.search.search_config_recipes import (
            EDGE_HYBRID_SEARCH_NODE_DISTANCE,
            EDGE_HYBRID_SEARCH_RRF,
        )

        base = EDGE_HYBRID_SEARCH_NODE_DISTANCE if center_node_uuid else EDGE_HYBRID_SEARCH_RRF
        # The recipes are module-level singletons; mutating `.limit` in place
        # would leak the limit into every other caller in the process.
        config = base.model_copy(deep=True)
        config.limit = resolved_limit

        results = await graphiti.search_(
            query=query,
            config=config,
            group_ids=resolved_groups,
            center_node_uuid=center_node_uuid,
        )

        edges = list(results.edges)
        if not include_superseded:
            edges = [
                edge
                for edge in edges
                if getattr(edge, "invalid_at", None) is None
                and getattr(edge, "expired_at", None) is None
            ]

        return SearchFactsResponse(
            query=query,
            searched_group_ids=resolved_groups,
            results=await _hydrate_facts(graphiti, edges),
        )
    except Exception as exc:  # noqa: BLE001 — boundary: everything becomes a ToolError
        log_failure("search_facts", exc)
        return SearchFactsResponse(query=query, error=classify_exception(exc))


async def search_entities(
    graphiti: Any,
    query: str,
    group_ids: Sequence[str] | None = None,
    limit: int | None = None,
    entity_labels: Sequence[str] | None = None,
    known_regions: Sequence[str] | None = None,
) -> SearchEntitiesResponse:
    """
    Hybrid search over entity nodes — "which things do we know about?"
    rather than "what is true about them".

    `entity_labels` filters to specific custom types (Capability, Product,
    Policy, ...) once the graph schema from DOC-17 is in use.
    """
    if not query or not query.strip():
        return SearchEntitiesResponse(
            query=query,
            error=make_error(ErrorCode.INVALID_ARGUMENT, "query must be a non-empty string"),
        )

    try:
        resolved_limit = normalise_limit(limit)
        requested_groups = resolve_search_scope(group_ids, known_regions)
        resolved_groups = await prune_to_populated_regions(graphiti, requested_groups)
        if not resolved_groups:
            return SearchEntitiesResponse(query=query, searched_group_ids=requested_groups)

        from graphiti_core.search.search_config_recipes import NODE_HYBRID_SEARCH_RRF
        from graphiti_core.search.search_filters import SearchFilters

        config = NODE_HYBRID_SEARCH_RRF.model_copy(deep=True)
        config.limit = resolved_limit

        search_filter = SearchFilters(node_labels=list(entity_labels) if entity_labels else None)

        results = await graphiti.search_(
            query=query,
            config=config,
            group_ids=resolved_groups,
            search_filter=search_filter,
        )

        return SearchEntitiesResponse(
            query=query,
            searched_group_ids=resolved_groups,
            results=await _hydrate_entities(graphiti, list(results.nodes)),
        )
    except Exception as exc:  # noqa: BLE001
        log_failure("search_entities", exc)
        return SearchEntitiesResponse(query=query, error=classify_exception(exc))


async def get_entity(
    graphiti: Any,
    uuid: str,
    region: str | None = None,
    include_facts: bool = True,
    include_superseded: bool = False,
    known_regions: Sequence[str] | None = None,
) -> GetEntityResponse:
    """
    Look up one entity by UUID, with its attached relationships.

    `region` matters on FalkorDB, where the entity only exists in its own
    region's graph. When it is omitted the entity is searched for across
    every known region rather than in whichever graph the shared driver
    happens to be bound to — see the module docstring.
    """
    if not uuid or not uuid.strip():
        return GetEntityResponse(
            error=make_error(ErrorCode.INVALID_ARGUMENT, "uuid must be a non-empty string")
        )

    try:
        from graphiti_core.edges import EntityEdge
        from graphiti_core.nodes import EntityNode

        if region:
            candidates = normalise_group_ids([region], known_regions) or [region]
        else:
            candidates = list(known_regions) if known_regions else []
        candidates = await prune_to_populated_regions(graphiti, candidates) or [None]  # type: ignore[list-item]

        node = None
        found_region: str | None = None
        for candidate in candidates:
            driver = await _driver_for_region(graphiti, candidate)
            try:
                node = await EntityNode.get_by_uuid(driver, uuid)
                found_region = candidate
                break
            except Exception as exc:  # noqa: BLE001
                # graphiti-core raises NodeNotFoundError here, but it has moved
                # module between versions; match on the name so a relocation
                # does not turn a clean NOT_FOUND into an INTERNAL_ERROR.
                if "notfound" in type(exc).__name__.lower():
                    continue
                raise

        if node is None:
            return GetEntityResponse(
                error=make_error(
                    ErrorCode.NOT_FOUND,
                    f"No entity with uuid {uuid!r} exists in "
                    + (f"region {region!r}." if region else "any known region."),
                )
            )

        entities = await _hydrate_entities(graphiti, [node])

        facts: list[FactResult] = []
        if include_facts:
            edges = await EntityEdge.get_by_node_uuid(
                await _driver_for_region(graphiti, found_region), uuid
            )
            if not include_superseded:
                edges = [
                    edge
                    for edge in edges
                    if getattr(edge, "invalid_at", None) is None
                    and getattr(edge, "expired_at", None) is None
                ]
            facts = await _hydrate_facts(graphiti, edges)
            facts.sort(
                key=lambda f: f.temporal.valid_at or datetime.min.replace(tzinfo=UTC),
                reverse=True,
            )

        return GetEntityResponse(entity=entities[0] if entities else None, facts=facts)
    except Exception as exc:  # noqa: BLE001
        log_failure("get_entity", exc)
        return GetEntityResponse(error=classify_exception(exc))


async def list_episodes(
    graphiti: Any,
    group_ids: Sequence[str] | None = None,
    limit: int | None = None,
    known_regions: Sequence[str] | None = None,
) -> ListEpisodesResponse:
    """
    List ingested episodes, newest UUID first, optionally scoped to regions.

    This is the audit view: it answers "what source material is actually in
    the graph for this region?" and makes a broken ingestion run visible
    without opening a graph browser.

    `limit` is applied **per region**, not to the combined result. A global
    cap would silently hide whole regions behind whichever one sorted first,
    which defeats the purpose of an audit view.
    """
    try:
        resolved_limit = normalise_limit(limit)
        requested_groups = resolve_search_scope(group_ids, known_regions)
        resolved_groups = await prune_to_populated_regions(graphiti, requested_groups)

        from graphiti_core.nodes import EpisodicNode

        # One query per region: on FalkorDB each region is its own graph, so a
        # single multi-group query would only ever see one of them.
        episodes: list[Any] = []
        for region in resolved_groups:
            driver = await _driver_for_region(graphiti, region)
            try:
                episodes.extend(
                    await EpisodicNode.get_by_group_ids(driver, [region], limit=resolved_limit)
                )
            except Exception:  # noqa: BLE001
                # Defence in depth behind prune_to_populated_regions: one bad
                # region must not blank out the audit view for the others.
                logger.warning("Episode listing failed for region %s", region, exc_info=True)

        return ListEpisodesResponse(
            group_ids=requested_groups,
            results=[_episode_result(ep) for ep in episodes],
        )
    except Exception as exc:  # noqa: BLE001
        log_failure("list_episodes", exc)
        return ListEpisodesResponse(error=classify_exception(exc))


async def add_episode(
    graphiti: Any,
    content: str,
    provenance: Provenance,
    reference_time: datetime | None = None,
    entity_types: dict[str, Any] | None = None,
    edge_types: dict[str, Any] | None = None,
) -> AddEpisodeResponse:
    """
    Ingest one unit of content as an episode, with provenance attached.

    This is the write half of the MCP surface. It enforces the invariant the
    rest of the system depends on: `group_id` is always the region, and
    `source_description` is always an encoded Provenance — never free text.
    That is why the tool takes a `Provenance` rather than a raw
    `source_description` string; there is no way to call it and end up with
    an unattributable fact in the graph.
    """
    if not content or not content.strip():
        return AddEpisodeResponse(
            error=make_error(ErrorCode.INVALID_ARGUMENT, "content must be a non-empty string")
        )

    try:
        from graphiti_core.nodes import EpisodeType

        effective_time = (
            reference_time
            or provenance.document_date
            or provenance.ingestion_timestamp
            or datetime.now(UTC)
        )

        result = await graphiti.add_episode(
            name=provenance.episode_name(),
            episode_body=content,
            source_description=encode_provenance(provenance),
            reference_time=effective_time,
            source=EpisodeType.text,
            group_id=provenance.region,
            entity_types=entity_types,
            edge_types=edge_types,
        )

        return AddEpisodeResponse(
            episode_uuid=result.episode.uuid,
            entities_created=len(result.nodes),
            facts_created=len(result.edges),
            entity_names=[node.name for node in result.nodes],
        )
    except Exception as exc:  # noqa: BLE001
        log_failure("add_episode", exc)
        return AddEpisodeResponse(error=classify_exception(exc))


async def delete_episode(
    graphiti: Any,
    uuid: str,
    region: str | None = None,
    known_regions: Sequence[str] | None = None,
) -> DeleteEpisodeResponse:
    """
    Remove an episode and the facts it alone produced.

    Graphiti's `remove_episode` keeps entities and edges that other episodes
    also support, so this is safe to use to retract a single bad document
    without collapsing the surrounding graph.
    """
    if not uuid or not uuid.strip():
        return DeleteEpisodeResponse(
            error=make_error(ErrorCode.INVALID_ARGUMENT, "uuid must be a non-empty string")
        )

    try:
        region = region or await _find_episode_region(graphiti, uuid, known_regions)
        await _remove_episode(graphiti, uuid, region)
        return DeleteEpisodeResponse(episode_uuid=uuid, deleted=True)
    except Exception as exc:  # noqa: BLE001
        if "notfound" in type(exc).__name__.lower():
            return DeleteEpisodeResponse(
                episode_uuid=uuid,
                error=make_error(ErrorCode.NOT_FOUND, f"No episode with uuid {uuid!r} exists."),
            )
        log_failure("delete_episode", exc)
        return DeleteEpisodeResponse(episode_uuid=uuid, error=classify_exception(exc))


async def graph_status(
    graphiti: Any, known_regions: Sequence[str] | None = None
) -> GraphStatusResponse:
    """
    Cheap health probe: is the backend reachable, and what is in it?

    Deliberately does no LLM or embedding work, so it distinguishes "the
    graph DB is down" from "the model provider is down" — the two failure
    modes that otherwise look identical from a failing search.
    """
    try:
        provider = getattr(graphiti.driver, "provider", None)
        backend = getattr(provider, "value", str(provider)) if provider else "unknown"

        regions = [r for r in (known_regions or [])]
        episode_count = 0
        present: list[str] = []

        if regions:
            from graphiti_core.nodes import EpisodicNode

            for region in await prune_to_populated_regions(graphiti, regions):
                driver = await _driver_for_region(graphiti, region)
                try:
                    episodes = await EpisodicNode.get_by_group_ids(driver, [region])
                except Exception:  # noqa: BLE001
                    logger.warning("Status probe failed for region %s", region, exc_info=True)
                    continue
                if episodes:
                    present.append(region)
                    episode_count += len(episodes)

        return GraphStatusResponse(
            backend=backend,
            connected=True,
            group_ids=present,
            episode_count=episode_count,
            indices_ready=True,
        )
    except Exception as exc:  # noqa: BLE001
        log_failure("graph_status", exc)
        return GraphStatusResponse(
            backend="unknown", connected=False, error=classify_exception(exc)
        )


# ---------------------------------------------------------------------------
# Enterprise RAG Extension Handlers
# ---------------------------------------------------------------------------


async def ingest_document(
    graphiti: Any,
    file_path: str,
    region: str | None = None,
    lifecycle_stage: str | None = None,
    source_context: dict[str, str] | None = None,
    force: bool = False,
    use_llm_blurbs: bool = True,
    known_regions: Sequence[str] | None = None,
) -> IngestDocumentResponse:
    """
    Full document intake pipeline wrapper: parse, segment, blurb, tag, submit.
    """
    from pathlib import Path

    if not file_path or not file_path.strip():
        return IngestDocumentResponse(
            error=make_error(ErrorCode.INVALID_ARGUMENT, "file_path must be a non-empty string")
        )
    path = Path(file_path).resolve()
    if not path.exists():
        return IngestDocumentResponse(
            error=make_error(ErrorCode.NOT_FOUND, f"File not found: {file_path}")
        )
    if region and known_regions and region.upper() not in {r.upper() for r in known_regions}:
        return IngestDocumentResponse(
            error=make_error(
                ErrorCode.INVALID_ARGUMENT,
                f"Unknown region {region!r}. Known regions: {', '.join(known_regions)}.",
            )
        )
    try:
        from knowledge_engine.ingestion.pipeline import add_document

        episodes = await add_document(
            file_path=path,
            region=region,
            lifecycle_stage=lifecycle_stage,
            source_context=source_context,
            graphiti_client=graphiti,
            use_llm_blurbs=use_llm_blurbs,
            force=force,
        )
        final_stage = episodes[0].metadata.gl_agl_stage if episodes else lifecycle_stage
        final_ctx = episodes[0].metadata.source_context if episodes else source_context
        return IngestDocumentResponse(
            source_document_id=path.name,
            file_path=str(path),
            episodes_created=len(episodes),
            extractable_episodes=len(episodes),
            skipped_episodes=0,
            region=region or "GLOBAL",
            lifecycle_stage=final_stage,
            source_context=final_ctx,
            already_ingested=len(episodes) == 0 and not force,
        )
    except Exception as exc:  # noqa: BLE001
        log_failure("ingest_document", exc)
        return IngestDocumentResponse(error=classify_exception(exc))


async def delete_document(
    graphiti: Any,
    source_document_id: str | None = None,
    source_filename: str | None = None,
    region: str | None = None,
    known_regions: Sequence[str] | None = None,
) -> DeleteDocumentResponse:
    """
    Retract an entire document and its derived episodes from the graph.
    """
    doc_id = source_document_id or source_filename
    if not doc_id or not doc_id.strip():
        return DeleteDocumentResponse(
            error=make_error(
                ErrorCode.INVALID_ARGUMENT,
                "Must provide source_document_id or source_filename",
            )
        )
    try:
        target_regions = normalise_group_ids([region] if region else None, known_regions) or (
            list(known_regions) if known_regions else []
        )
        target_regions = await prune_to_populated_regions(graphiti, target_regions)
        from graphiti_core.nodes import EpisodicNode

        episodes_to_delete: list[tuple[str, str]] = []
        for reg in target_regions:
            driver = await _driver_for_region(graphiti, reg)
            eps = await EpisodicNode.get_by_group_ids(driver, [reg], limit=MAX_LIMIT)
            for ep in eps:
                prov = decode_provenance(getattr(ep, "source_description", None))
                if prov and (
                    prov.source_document_id == doc_id or prov.source_filename == doc_id
                ):
                    episodes_to_delete.append((ep.uuid, reg))

        deleted_count = 0
        for ep_uuid, reg in episodes_to_delete:
            try:
                await _remove_episode(graphiti, ep_uuid, reg)
                deleted_count += 1
            except Exception:  # noqa: BLE001 - one bad episode shouldn't stop the rest
                logger.warning("Could not delete episode %s in %s", ep_uuid, reg, exc_info=True)

        return DeleteDocumentResponse(
            source_document_id=doc_id,
            episodes_deleted=deleted_count,
            deleted=deleted_count > 0,
        )
    except Exception as exc:  # noqa: BLE001
        log_failure("delete_document", exc)
        return DeleteDocumentResponse(error=classify_exception(exc))


async def get_ingestion_status(
    graphiti: Any,
    file_path: str | None = None,
    source_document_id: str | None = None,
    known_regions: Sequence[str] | None = None,
) -> GetIngestionStatusResponse:
    """
    Check idempotency & ingestion status for a document.
    """
    from pathlib import Path

    if not file_path and not source_document_id:
        return GetIngestionStatusResponse(
            error=make_error(
                ErrorCode.INVALID_ARGUMENT, "Must provide file_path or source_document_id"
            )
        )
    try:
        doc_id = source_document_id
        file_hash = None
        if file_path:
            p = Path(file_path)
            if p.exists():
                from knowledge_engine.ingestion.manifest import calculate_sha256

                file_hash = calculate_sha256(p)
                if not doc_id:
                    doc_id = p.name

        target_regions = resolve_search_scope(None, known_regions)
        target_regions = await prune_to_populated_regions(graphiti, target_regions)
        from graphiti_core.nodes import EpisodicNode

        matching_episodes = []
        found_regions: set[str] = set()
        timestamps = []

        for reg in target_regions:
            driver = await _driver_for_region(graphiti, reg)
            eps = await EpisodicNode.get_by_group_ids(driver, [reg], limit=MAX_LIMIT)
            for ep in eps:
                prov = decode_provenance(getattr(ep, "source_description", None))
                if prov and (
                    (
                        doc_id
                        and (prov.source_document_id == doc_id or prov.source_filename == doc_id)
                    )
                    or (file_hash and getattr(prov, "file_hash", None) == file_hash)
                ):
                    matching_episodes.append(ep)
                    found_regions.add(reg)
                    if prov.ingestion_timestamp:
                        timestamps.append(prov.ingestion_timestamp)

        return GetIngestionStatusResponse(
            file_path=file_path,
            source_document_id=doc_id,
            file_hash=file_hash,
            ingested=len(matching_episodes) > 0,
            episode_count=len(matching_episodes),
            regions=sorted(found_regions),
            ingestion_timestamps=timestamps,
        )
    except Exception as exc:  # noqa: BLE001
        log_failure("get_ingestion_status", exc)
        return GetIngestionStatusResponse(error=classify_exception(exc))


async def get_entity_subgraph(
    graphiti: Any,
    uuid: str,
    depth: int = 1,
    region: str | None = None,
    include_superseded: bool = False,
    known_regions: Sequence[str] | None = None,
) -> GetEntitySubgraphResponse:
    """
    Extract an N-hop neighborhood subgraph around a center entity.
    """
    if not uuid or not uuid.strip():
        return GetEntitySubgraphResponse(
            error=make_error(ErrorCode.INVALID_ARGUMENT, "uuid must be a non-empty string")
        )
    try:
        from knowledge_engine.retrieval.traversal import resolve_hop_limit

        bounded_depth = resolve_hop_limit(depth)

        from graphiti_core.edges import EntityEdge
        from graphiti_core.nodes import EntityNode

        candidates = normalise_group_ids([region] if region else None, known_regions) or (
            list(known_regions) if known_regions else []
        )
        candidates = await prune_to_populated_regions(graphiti, candidates) or [None]  # type: ignore[list-item]

        center_node = None
        found_region = None
        for cand in candidates:
            driver = await _driver_for_region(graphiti, cand)
            try:
                center_node = await EntityNode.get_by_uuid(driver, uuid)
                found_region = cand
                break
            except Exception as exc:  # noqa: BLE001
                if "notfound" in type(exc).__name__.lower():
                    continue
                raise

        if not center_node:
            return GetEntitySubgraphResponse(
                error=make_error(ErrorCode.NOT_FOUND, f"No entity with uuid {uuid!r} found.")
            )

        driver = await _driver_for_region(graphiti, found_region)
        visited_nodes: dict[str, Any] = {uuid: center_node}
        visited_edges: dict[str, Any] = {}

        current_frontier = [uuid]
        for _ in range(bounded_depth):
            next_frontier = []
            for curr_uuid in current_frontier:
                edges = await EntityEdge.get_by_node_uuid(driver, curr_uuid)
                for edge in edges:
                    if not include_superseded:
                        if getattr(edge, "invalid_at", None) or getattr(edge, "expired_at", None):
                            continue
                    visited_edges[edge.uuid] = edge
                    target_uuid = (
                        edge.target_node_uuid
                        if edge.source_node_uuid == curr_uuid
                        else edge.source_node_uuid
                    )
                    if target_uuid not in visited_nodes:
                        try:
                            n = await EntityNode.get_by_uuid(driver, target_uuid)
                            visited_nodes[target_uuid] = n
                            next_frontier.append(target_uuid)
                        except Exception:  # noqa: BLE001
                            pass
            current_frontier = next_frontier

        hydrated_nodes = await _hydrate_entities(graphiti, list(visited_nodes.values()))
        hydrated_edges = await _hydrate_facts(graphiti, list(visited_edges.values()))

        center_hydrated = next((n for n in hydrated_nodes if n.uuid == uuid), None)
        other_hydrated = [n for n in hydrated_nodes if n.uuid != uuid]

        return GetEntitySubgraphResponse(
            center_entity_uuid=uuid,
            center_entity=center_hydrated,
            depth=bounded_depth,
            connected_entities=other_hydrated,
            edges=hydrated_edges,
        )
    except Exception as exc:  # noqa: BLE001
        log_failure("get_entity_subgraph", exc)
        return GetEntitySubgraphResponse(error=classify_exception(exc))


async def multi_query_search(
    graphiti: Any,
    query: str,
    group_ids: Sequence[str] | None = None,
    limit: int | None = None,
    include_superseded: bool = False,
    known_regions: Sequence[str] | None = None,
) -> MultiQuerySearchResponse:
    """
    HyDE and multi-query search decomposition for complex queries.
    """
    import asyncio

    if not query or not query.strip():
        return MultiQuerySearchResponse(
            original_query=query,
            error=make_error(ErrorCode.INVALID_ARGUMENT, "query must be a non-empty string"),
        )
    try:
        resolved_limit = normalise_limit(limit)
        requested_groups = resolve_search_scope(group_ids, known_regions)
        resolved_groups = await prune_to_populated_regions(graphiti, requested_groups)

        expanded_queries = [
            query,
            f"{query} overview specifications",
            f"{query} configuration threshold rules",
        ]

        search_tasks = [
            search_facts(
                graphiti,
                q,
                group_ids=resolved_groups,
                limit=resolved_limit,
                include_superseded=include_superseded,
                known_regions=known_regions,
            )
            for q in expanded_queries
        ]
        responses = await asyncio.gather(*search_tasks, return_exceptions=True)

        from knowledge_engine.retrieval.fusion import weighted_rrf

        ranked_lists: dict[Any, list[str]] = {}
        fact_by_uuid: dict[str, FactResult] = {}

        for idx, resp in enumerate(responses):
            if isinstance(resp, SearchFactsResponse) and resp.ok:
                sig_name = f"query_var_{idx}"
                uuids = []
                for fact_res in resp.results:
                    fact_by_uuid[fact_res.uuid] = fact_res
                    uuids.append(fact_res.uuid)
                ranked_lists[sig_name] = uuids

        if not fact_by_uuid:
            return MultiQuerySearchResponse(
                original_query=query,
                expanded_queries=expanded_queries,
                searched_group_ids=resolved_groups,
                results=[],
            )

        fused = weighted_rrf(ranked_lists, limit=resolved_limit)
        merged_results = [fact_by_uuid[item.uuid] for item in fused if item.uuid in fact_by_uuid]

        return MultiQuerySearchResponse(
            original_query=query,
            expanded_queries=expanded_queries,
            searched_group_ids=resolved_groups,
            results=merged_results,
        )
    except Exception as exc:  # noqa: BLE001
        log_failure("multi_query_search", exc)
        return MultiQuerySearchResponse(original_query=query, error=classify_exception(exc))


async def compare_documents(
    graphiti: Any,
    doc_a_id: str,
    doc_b_id: str,
    topic: str | None = None,
    group_ids: Sequence[str] | None = None,
    known_regions: Sequence[str] | None = None,
) -> CompareDocumentsResponse:
    """
    Compare facts and statements extracted from Document A vs Document B.
    """
    if not doc_a_id or not doc_a_id.strip() or not doc_b_id or not doc_b_id.strip():
        return CompareDocumentsResponse(
            error=make_error(
                ErrorCode.INVALID_ARGUMENT, "doc_a_id and doc_b_id must be non-empty strings"
            )
        )
    try:
        search_query = topic if topic and topic.strip() else "specifications policies configuration"
        search_res = await search_facts(
            graphiti,
            query=search_query,
            group_ids=group_ids,
            limit=MAX_LIMIT,
            include_superseded=True,
            known_regions=known_regions,
        )

        doc_a_facts: list[FactResult] = []
        doc_b_facts: list[FactResult] = []
        common_entity_uuids: set[str] = set()

        if search_res.ok:
            for fact in search_res.results:
                belongs_to_a = any(
                    env.record
                    and (
                        env.record.source_document_id == doc_a_id
                        or env.record.source_filename == doc_a_id
                    )
                    for env in fact.provenance
                )
                belongs_to_b = any(
                    env.record
                    and (
                        env.record.source_document_id == doc_b_id
                        or env.record.source_filename == doc_b_id
                    )
                    for env in fact.provenance
                )

                if belongs_to_a:
                    doc_a_facts.append(fact)
                    common_entity_uuids.add(fact.source_node_uuid)
                    common_entity_uuids.add(fact.target_node_uuid)
                if belongs_to_b:
                    doc_b_facts.append(fact)
                    common_entity_uuids.add(fact.source_node_uuid)
                    common_entity_uuids.add(fact.target_node_uuid)

        common_entities: list[EntityResult] = []
        for node_uuid in common_entity_uuids:
            ent_res = await get_entity(
                graphiti, uuid=node_uuid, include_facts=False, known_regions=known_regions
            )
            if ent_res.ok and ent_res.entity:
                common_entities.append(ent_res.entity)

        conflicting_facts = []
        for fa in doc_a_facts:
            for fb in doc_b_facts:
                if (
                    fa.source_node_uuid == fb.source_node_uuid
                    and fa.target_node_uuid == fb.target_node_uuid
                    and fa.relation_name == fb.relation_name
                    and fa.fact != fb.fact
                ):
                    conflicting_facts.append(
                        {
                            "relation": fa.relation_name,
                            "doc_a_fact": fa.fact,
                            "doc_b_fact": fb.fact,
                        }
                    )

        summary = (
            f"Compared '{doc_a_id}' ({len(doc_a_facts)} facts) vs '{doc_b_id}' ({len(doc_b_facts)} facts). "
            f"Found {len(common_entities)} common entities and {len(conflicting_facts)} potential conflicts."
        )

        return CompareDocumentsResponse(
            doc_a_id=doc_a_id,
            doc_b_id=doc_b_id,
            topic=topic,
            doc_a_facts=doc_a_facts,
            doc_b_facts=doc_b_facts,
            common_entities=common_entities,
            conflicting_facts=conflicting_facts,
            diff_summary=summary,
        )
    except Exception as exc:  # noqa: BLE001
        log_failure("compare_documents", exc)
        return CompareDocumentsResponse(
            doc_a_id=doc_a_id, doc_b_id=doc_b_id, error=classify_exception(exc)
        )


async def explore_topics(
    graphiti: Any,
    group_ids: Sequence[str] | None = None,
    limit: int | None = None,
    known_regions: Sequence[str] | None = None,
) -> ExploreTopicsResponse:
    """
    Surface high-level topic clusters across Graphiti Leiden communities.
    """
    try:
        resolved_limit = normalise_limit(limit)
        requested_groups = resolve_search_scope(group_ids, known_regions)
        resolved_groups = await prune_to_populated_regions(graphiti, requested_groups)

        from graphiti_core.nodes import CommunityNode

        clusters: list[CommunityCluster] = []
        for reg in resolved_groups:
            driver = await _driver_for_region(graphiti, reg)
            try:
                comm_nodes = await CommunityNode.get_by_group_ids(driver, [reg])
                for node in comm_nodes[:resolved_limit]:
                    clusters.append(
                        CommunityCluster(
                            community_id=node.uuid,
                            name=getattr(node, "name", "Community"),
                            summary=getattr(node, "summary", "") or "",
                            entity_count=len(getattr(node, "entity_uuids", []) or []),
                            group_id=reg,
                        )
                    )
            except Exception:  # noqa: BLE001
                logger.warning("Community query failed for region %s", reg, exc_info=True)

        return ExploreTopicsResponse(group_ids=requested_groups, communities=clusters)
    except Exception as exc:  # noqa: BLE001
        log_failure("explore_topics", exc)
        return ExploreTopicsResponse(error=classify_exception(exc))


async def trace_fact_history(
    graphiti: Any,
    entity_uuid: str,
    relation_name: str | None = None,
    region: str | None = None,
    known_regions: Sequence[str] | None = None,
) -> TraceFactHistoryResponse:
    """
    Audit temporal history of relationships for an entity across document revisions.
    """
    if not entity_uuid or not entity_uuid.strip():
        return TraceFactHistoryResponse(
            error=make_error(ErrorCode.INVALID_ARGUMENT, "entity_uuid must be a non-empty string")
        )
    try:
        ent_res = await get_entity(
            graphiti,
            uuid=entity_uuid,
            region=region,
            include_facts=True,
            include_superseded=True,
            known_regions=known_regions,
        )
        if not ent_res.ok or not ent_res.entity:
            return TraceFactHistoryResponse(
                entity_uuid=entity_uuid,
                error=ent_res.error
                or make_error(ErrorCode.NOT_FOUND, f"Entity {entity_uuid!r} not found."),
            )

        history_entries: list[FactHistoryEntry] = []
        for fact_res in ent_res.facts:
            if relation_name and fact_res.relation_name.upper() != relation_name.upper():
                continue
            is_disputed = fact_res.attributes.get("disputed", False)
            history_entries.append(
                FactHistoryEntry(
                    fact_uuid=fact_res.uuid,
                    fact=fact_res.fact,
                    relation_name=fact_res.relation_name,
                    temporal=fact_res.temporal,
                    provenance=fact_res.provenance,
                    disputed=is_disputed,
                )
            )

        return TraceFactHistoryResponse(
            entity_uuid=entity_uuid,
            entity_name=ent_res.entity.name,
            relation_name=relation_name,
            history=history_entries,
        )
    except Exception as exc:  # noqa: BLE001
        log_failure("trace_fact_history", exc)
        return TraceFactHistoryResponse(entity_uuid=entity_uuid, error=classify_exception(exc))

