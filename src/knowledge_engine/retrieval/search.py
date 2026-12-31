"""
retrieval/search.py  —  DOC-24
================================
Configure Graphiti hybrid search: BM25 (lexical) + embedding (semantic) +
graph traversal (BFS), fused into a single ranked result list.

DOC-24 acceptance criteria:
  - Enable and configure Graphiti's built-in fused search
  - Confirm re-ranking/expansion by distance from a specific starting node works
  → Achieved via two parallel search_() calls (BM25 + cosine), each bounded
    with apply_hop_limit() so BFS traversal is active and capped.

This module is the ONLY assembler for the retrieval pipeline. It composes:
  - traversal.py (DOC-26) — hop-bounded BFS via apply_hop_limit()
  - tuning/       (DOC-25) — lexical/semantic rank-contribution weights
  - fusion.py     (DOC-39) — weighted RRF across BM25 and cosine signals

DOC-38 (BM25 full-text index over extracted content and aliases):
  Graphiti builds a full-text BM25 index natively over every episode it
  ingests (EdgeSearchMethod.bm25). No separate indexing library is needed.
  Entity alias coverage is provided by _expand_lexical_query(), which
  prepends canonical names to the BM25 query so aliases like
  "obstacle detection" → "proximity_sensor_capability" are matched.

Design rules (CLAUDE.md):
  - Inject the Graphiti client — never call get_graphiti_client() here.
  - Never mutate a recipe from search_config_recipes; apply_hop_limit()
    returns a deep copy.
  - get_settings() is imported read-only from config.py (allowed).
  - AliasRegistry is imported read-only from graph/resolution.py (allowed —
    the rule bans editing graph/, not importing from it).

Owner: DOC-24 (Mahad).
Epic:  Retrieval (DOC-23 through DOC-39)
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Literal, cast

from graphiti_core.search.search_config import (
    CommunitySearchConfig,
    CommunitySearchMethod,
    EdgeSearchConfig,
    EdgeSearchMethod,
    EpisodeSearchConfig,
    EpisodeSearchMethod,
    NodeSearchConfig,
    NodeSearchMethod,
    SearchConfig,
)

from knowledge_engine.config import get_settings
from knowledge_engine.mcp.provenance import decode_provenance
from knowledge_engine.retrieval.fusion import Signal, SignalWeights, weighted_rrf
from knowledge_engine.retrieval.traversal import apply_hop_limit
from knowledge_engine.retrieval.tuning import load_weights

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Base search config templates (module-level singletons — never mutated).
# apply_hop_limit() always deep-copies before modifying.
# ---------------------------------------------------------------------------

# DOC-38: explicit BM25 recipe — Graphiti's native full-text index.
# Alias-expanded query is sent to this config (see _expand_lexical_query).
_LEXICAL_BASE = SearchConfig(
    edge_config=EdgeSearchConfig(search_methods=[EdgeSearchMethod.bm25]),
    node_config=NodeSearchConfig(search_methods=[NodeSearchMethod.bm25]),
    episode_config=EpisodeSearchConfig(search_methods=[EpisodeSearchMethod.bm25]),
    community_config=CommunitySearchConfig(search_methods=[CommunitySearchMethod.bm25]),
)

# Semantic recipe — cosine embedding similarity.
_SEMANTIC_BASE = SearchConfig(
    edge_config=EdgeSearchConfig(search_methods=[EdgeSearchMethod.cosine_similarity]),
    node_config=NodeSearchConfig(search_methods=[NodeSearchMethod.cosine_similarity]),
    # Episodes have no cosine method; fall back to BM25 for episode recall.
    episode_config=EpisodeSearchConfig(search_methods=[EpisodeSearchMethod.bm25]),
    community_config=CommunitySearchConfig(
        search_methods=[CommunitySearchMethod.cosine_similarity]
    ),
)


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------


@dataclass
class SearchResult:
    """
    A single result from the hybrid knowledge search.

    Returned by KnowledgeSearcher.search() and consumed by mcp/tools/.

    Fields
    ------
    text               — The edge fact or entity name.
    source_document_id — Originating document (from edge.attributes or
                         parsed from source_description if attributes empty).
    region             — The group_id this edge belongs to (e.g. "AU").
    lifecycle_stage    — "GL", "AGL", "DRAFT", … or None if omitted.
    source_context     — Extensible key-value source metadata dictionary or None.
    page_range         — (start, end) page tuple or None if unavailable.
    relevance_score    — Weighted RRF score; higher = better match.
    is_cross_region    — True when the result came from a region different
                         from the one requested (cross-region fallback fired).
    """

    text: str
    source_document_id: str
    region: str
    lifecycle_stage: str | None = None
    source_context: dict[str, str] | None = None
    page_range: tuple[int, int] | None = None
    relevance_score: float = 0.0
    is_cross_region: bool = False


# ---------------------------------------------------------------------------
# KnowledgeSearcher
# ---------------------------------------------------------------------------


class KnowledgeSearcher:
    """
    Project-level wrapper around Graphiti's hybrid search.

    Inject the Graphiti client — never construct it here.

    Parameters
    ----------
    graphiti_client : Graphiti
        The connected Graphiti instance (from config.get_graphiti_client()
        or a test fake).
    hop_limit : int | None
        Graph traversal depth cap. None → traversal.py picks the default
        (currently 2). Passed to apply_hop_limit() on every search call.
    weights : SignalWeights | None
        Rank-contribution weights for weighted RRF. None → loaded lazily
        from retrieval/tuning/weights.yaml via load_weights().
    """

    def __init__(
        self,
        graphiti_client: Any,
        hop_limit: int | None = None,
        weights: SignalWeights | None = None,
    ) -> None:
        self.graphiti_client = graphiti_client
        self.hop_limit = hop_limit
        self._weights = weights if weights is not None else load_weights()
        self._alias_cache = self._load_alias_map()
        self._settings_cache = get_settings()

        # Two config pairs, precomputed once: "graphrag" (default) expands
        # each BM25/cosine hit via bounded BFS traversal through related
        # entities. "rag" is the same lexical+semantic fusion with BFS off --
        # single-hop, chunk-like retrieval, closer to what "standard RAG"
        # means elsewhere. Both read from the same graph; there is no
        # separate flat vector store. See apply_hop_limit(enable_bfs=...).
        self._lexical_config_graphrag = apply_hop_limit(
            _LEXICAL_BASE, hop_limit=self.hop_limit, enable_bfs=True
        )
        self._semantic_config_graphrag = apply_hop_limit(
            _SEMANTIC_BASE, hop_limit=self.hop_limit, enable_bfs=True
        )
        self._lexical_config_rag = apply_hop_limit(
            _LEXICAL_BASE, hop_limit=self.hop_limit, enable_bfs=False
        )
        self._semantic_config_rag = apply_hop_limit(
            _SEMANTIC_BASE, hop_limit=self.hop_limit, enable_bfs=False
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _expand_lexical_query(query: str, alias_map: dict[str, str]) -> str:
        """
        Expand query with canonical names for recognised aliases — DOC-38.

        E.g. "obstacle detection" in the query appends "proximity_sensor_capability"
        so Graphiti's BM25 index matches both the colloquial alias and the
        canonical entity name stored in the graph.
        """
        expanded = query
        q_lower = query.lower()
        for alias, canonical in alias_map.items():
            if alias.lower() in q_lower:
                expanded += f" {canonical}"
        return expanded

    @staticmethod
    def _load_alias_map() -> dict[str, str]:
        """Load alias → canonical map from graph/aliases.yaml. Returns {} on failure."""
        try:
            from knowledge_engine.graph.resolution import AliasRegistry

            return cast(dict[str, str], AliasRegistry.load_from_yaml().aliases)
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not load AliasRegistry; alias expansion disabled: %s", exc)
            return {}

    @staticmethod
    def _collect_edges(results: Any) -> tuple[dict[str, object], list[str]]:
        """
        Extract edges from a SearchResults object.

        Returns
        -------
        edge_map : uuid → EntityEdge
        uuids    : ordered list of UUIDs (best-ranked first, as Graphiti returned)
        """
        edge_map: dict[str, object] = {}
        uuids: list[str] = []
        for edge in results.edges:
            uid = edge.uuid
            if uid not in edge_map:
                edge_map[uid] = edge
                uuids.append(uid)
        return edge_map, uuids

    @staticmethod
    def _edge_to_result(
        edge: Any, score: float, is_cross_region: bool, episodes_by_uuid: dict[str, object]
    ) -> SearchResult:
        """
        Convert a raw EntityEdge + fused score into a SearchResult.

        Provenance is not stored in edge.attributes -- ingestion (pipeline.py)
        encodes it as a JSON Provenance blob in the source episode's
        source_description, the same convention mcp/handlers.py already reads
        via decode_provenance(). An edge references its source episode(s) via
        edge.episodes (a list of UUIDs); episodes_by_uuid is the pre-fetched
        batch lookup built by _fetch_source_episodes(). Falls back to
        attributes for any pre-existing data that predates this convention.
        """
        attrs = getattr(edge, "attributes", {}) or {}
        source_document_id = attrs.get("source_document_id", "unknown-document")
        lifecycle_stage = attrs.get("lifecycle_stage")
        source_context = attrs.get("source_context")
        page_range = attrs.get("page_range", None)
        region = getattr(edge, "group_id", None) or "GLOBAL"

        for episode_uuid in getattr(edge, "episodes", None) or []:
            episode = episodes_by_uuid.get(episode_uuid)
            if episode is None:
                continue
            prov = decode_provenance(getattr(episode, "source_description", None))
            if prov is not None:
                source_document_id = prov.source_document_id
                lifecycle_stage = prov.lifecycle_stage
                source_context = prov.source_context
                if not getattr(edge, "group_id", None):
                    region = prov.region
                if prov.page_start is not None:
                    page_range = (prov.page_start, prov.page_end or prov.page_start)
                break

        return SearchResult(
            text=str(getattr(edge, "fact", None) or getattr(edge, "name", "unknown fact")),
            source_document_id=source_document_id,
            region=region,
            lifecycle_stage=lifecycle_stage,
            source_context=source_context,
            page_range=page_range,
            relevance_score=score,
            is_cross_region=is_cross_region,
        )

    async def _fetch_source_episodes(self, edges: Any) -> dict[str, object]:
        """
        Batch-fetch the episodes referenced by a set of edges, grouped by
        region (an episode only exists in its own region's graph on
        FalkorDB), mirroring mcp/handlers.py::_fetch_episodes_by_uuid(). A
        single read query per region for already-stored data -- no LLM
        calls, no per-item failure risk to isolate.
        """
        from graphiti_core.nodes import EpisodicNode

        from knowledge_engine.mcp.handlers import _driver_for_region

        uuids_by_region: dict[str | None, list[str]] = {}
        for edge in edges:
            region = getattr(edge, "group_id", None)
            uuids_by_region.setdefault(region, []).extend(getattr(edge, "episodes", None) or [])

        found: dict[str, object] = {}
        for region, uuids in uuids_by_region.items():
            unique = list(dict.fromkeys(u for u in uuids if u))
            if not unique:
                continue
            driver = await _driver_for_region(self.graphiti_client, region)
            try:
                episodes = await EpisodicNode.get_by_uuids(driver, unique)
            except Exception:
                logger.warning("Episode fetch failed for region %s", region, exc_info=True)
                continue
            for episode in episodes:
                found[episode.uuid] = episode
        return found

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def search(
        self,
        query: str,
        region: str | None = None,
        max_results: int | None = None,
        lifecycle_stage: str | None = None,
        mode: Literal["graphrag", "rag"] = "graphrag",
    ) -> list[SearchResult]:
        """
        Hybrid search: BM25 (lexical, alias-expanded) + cosine (semantic),
        fused via weighted RRF.

        DOC-24: uses Graphiti's built-in search_() with separate BM25 and
        cosine configs so DOC-25 can weight them independently.

        DOC-25: lexical weight > semantic (see tuning/weights.yaml) because
        enterprise technical corpora are heavy in feature codes, part numbers,
        and region codes where embedding matching is measurably weaker.

        Parameters
        ----------
        query           : Natural-language or keyword question.
        region          : Limit search to this region code (e.g. "AU"). None →
                          search all known regions simultaneously.
        max_results     : Cap on returned results. None → return all fused results.
        lifecycle_stage : Filter by specific lifecycle stage (e.g. "GL"). None →
                          search across both lifecycle-neutral and lifecycle-tagged evidence.
        mode            : "graphrag" (default) expands each hit via bounded BFS
                          traversal through related entities before fusion.
                          "rag" fuses the raw BM25/cosine hits directly with no
                          graph-hop expansion — single-hop, chunk-like retrieval.
                          Same underlying data either way; this only toggles
                          traversal (DOC-26's apply_hop_limit(enable_bfs=...)).

        Returns
        -------
        Ranked list of SearchResult, best match first.
        Cross-region fallback: if region is given but returns no results,
        automatically retries across all known regions and sets
        is_cross_region=True on every result.
        """
        settings = self._settings_cache
        known_regions: list[str] = list(settings.known_regions)
        target_group_ids: list[str] = [region] if region else known_regions

        # --- DOC-38: alias expansion for BM25 lexical matching ---
        alias_map = self._alias_cache
        lexical_query = self._expand_lexical_query(query, alias_map)

        # --- DOC-26: bounded configs, precomputed per mode in __init__ ---
        if mode == "rag":
            lexical_config = self._lexical_config_rag
            semantic_config = self._semantic_config_rag
        else:
            lexical_config = self._lexical_config_graphrag
            semantic_config = self._semantic_config_graphrag

        # --- First pass: target region(s) ---
        lexical_res, semantic_res = await asyncio.gather(
            self.graphiti_client.search_(
                query=lexical_query,
                group_ids=target_group_ids,
                config=lexical_config,
            ),
            self.graphiti_client.search_(
                query=query,
                group_ids=target_group_ids,
                config=semantic_config,
            ),
        )

        is_cross_region = False

        # --- Cross-region fallback ---
        if region and not lexical_res.edges and not semantic_res.edges:
            logger.info(
                "No results for region=%r; retrying across all known regions: %s",
                region,
                known_regions,
            )
            target_group_ids = known_regions
            lexical_res, semantic_res = await asyncio.gather(
                self.graphiti_client.search_(
                    query=lexical_query,
                    group_ids=target_group_ids,
                    config=lexical_config,
                ),
                self.graphiti_client.search_(
                    query=query,
                    group_ids=target_group_ids,
                    config=semantic_config,
                ),
            )
            is_cross_region = True

        # --- Collect edges and ranked UUID lists per signal ---
        lex_map, lex_uuids = self._collect_edges(lexical_res)
        sem_map, sem_uuids = self._collect_edges(semantic_res)

        # Merge edge maps (lexical takes precedence for the same UUID).
        edge_map: dict[str, object] = {**sem_map, **lex_map}

        # --- DOC-39: weighted RRF fusion (DOC-25 weights: lexical > semantic) ---
        # With a lifecycle filter, cap only after filtering, or matching results
        # ranked below max_results would be cut before the filter sees them.
        fused = weighted_rrf(
            {Signal.LEXICAL: lex_uuids, Signal.SEMANTIC: sem_uuids},
            weights=self._weights,
            limit=None if lifecycle_stage else max_results,
        )

        # --- Map fused UUIDs back to SearchResult objects ---
        result_edges = [edge_map[item.uuid] for item in fused if item.uuid in edge_map]
        episodes_by_uuid = await self._fetch_source_episodes(result_edges)
        results = [
            self._edge_to_result(edge_map[item.uuid], item.score, is_cross_region, episodes_by_uuid)
            for item in fused
            if item.uuid in edge_map
        ]

        if lifecycle_stage:
            target_stage = lifecycle_stage.strip().upper()
            results = [
                r
                for r in results
                if r.lifecycle_stage and r.lifecycle_stage.upper() == target_stage
            ]
            results = results[:max_results] if max_results else results

        return results
