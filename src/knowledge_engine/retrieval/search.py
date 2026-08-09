"""
retrieval/search.py  —  DOC-24
================================
Hybrid search configuration: wires Graphiti's built-in BM25 + semantic
(embedding) + graph-traversal fusion into a callable interface this
project controls.

Retrieval is NOT a separate system to build — Graphiti's hybrid search
is already implemented. This module configures it, wraps it with
project-specific defaults, and exposes a clean interface so the MCP
server and tests don't call Graphiti directly.

Owner: teammate assigned to DOC-24.
Epic:  Retrieval (DOC-23 through DOC-28)

What belongs here
-----------------
- KnowledgeSearcher class (wraps graphiti_client.search())
  with these configurable behaviours:
    - region_scope: str | None — if set, scope the search to one group_id
      (region); if None, search across all regions
    - max_results: int — cap on returned results (default: 10)
    - hop_limit: int — max graph traversal hops (see traversal.py);
      must ALWAYS be bounded; no open-ended traversal
    - weight_config: loaded from tuning/ (lexical vs semantic ratio)

- search(query: str, region: str | None = None) → list[SearchResult]
  The single public method. Returns a ranked list of results with:
    - fact / entity text
    - source provenance (document_id, region, lifecycle_stage, page)
    - confidence / relevance score
    - whether this is a cross-region result

  If no results are found in the requested region, the method should
  automatically re-query across all regions and flag cross-region results
  in the response. This is the core behaviour that check_feature_exists()
  (mcp/tools/) depends on.

SearchResult typing note
------------------------
Define a SearchResult TypedDict or dataclass here (or import from a
shared types module if one is created). The MCP server and tests will
import this type — keep it stable once defined.

What does NOT belong here
--------------------------
- Lexical/semantic weight values → retrieval/tuning/
- Graph traversal hop logic      → retrieval/traversal.py
- MCP tool wrappers              → mcp/tools/

Key references
--------------
- Graphiti search() API: https://help.getzep.com/graphiti (search "hybrid search")
- Implementation plan §6 (Component 3: Retrieval)
- DOC-24 acceptance criteria
"""

from dataclasses import dataclass


@dataclass
class SearchResult:
    """
    A single result from the hybrid knowledge search.

    Returned by KnowledgeSearcher.search() and consumed by mcp/tools/.
    """

    text: str
    source_document_id: str
    region: str
    lifecycle_stage: str
    page_range: tuple[int, int] | None
    relevance_score: float
    is_cross_region: bool


class KnowledgeSearcher:
    """
    Project-level wrapper around Graphiti's hybrid search.

    Inject the Graphiti client from config.py.
    """

    def __init__(self, graphiti_client, weight_config=None, hop_limit=1):
        self.graphiti_client = graphiti_client
        
        if weight_config is None:
            from knowledge_engine.retrieval.tuning import load_weights
            self.weight_config = load_weights()
        else:
            self.weight_config = weight_config
            
        self.hop_limit = hop_limit

        from knowledge_engine.graph.resolution import AliasRegistry
        self.alias_registry = AliasRegistry.load_from_yaml()

    def _expand_lexical_query(self, query: str) -> str:
        """Expand the query with canonical names for any recognized aliases."""
        expanded = query
        query_lower = query.lower()
        for alias, canonical in self.alias_registry.aliases.items():
            if alias.lower() in query_lower:
                expanded += f" {canonical}"
        return expanded

    async def search(self, query: str, region: str | None = None) -> list[SearchResult]:
        from knowledge_engine.config import get_settings
        import asyncio
        from graphiti_core.search.search_config import (
            SearchConfig, EdgeSearchConfig, NodeSearchConfig,
            EpisodeSearchConfig, CommunitySearchConfig,
            EdgeSearchMethod, NodeSearchMethod, CommunitySearchMethod,
            EpisodeSearchMethod
        )
        
        settings = get_settings()
        known_regions = settings.known_regions
        target_group_ids = [region] if region else list(known_regions)
        is_cross_region = False

        lexical_config = SearchConfig(
            edge_config=EdgeSearchConfig(search_methods=[EdgeSearchMethod.bm25]),
            node_config=NodeSearchConfig(search_methods=[NodeSearchMethod.bm25]),
            episode_config=EpisodeSearchConfig(search_methods=[EpisodeSearchMethod.bm25]),
            community_config=CommunitySearchConfig(search_methods=[CommunitySearchMethod.bm25])
        )

        semantic_config = SearchConfig(
            edge_config=EdgeSearchConfig(search_methods=[EdgeSearchMethod.cosine_similarity]),
            node_config=NodeSearchConfig(search_methods=[NodeSearchMethod.cosine_similarity]),
            episode_config=EpisodeSearchConfig(search_methods=[EpisodeSearchMethod.bm25]), # Fallback
            community_config=CommunitySearchConfig(search_methods=[CommunitySearchMethod.cosine_similarity])
        )

        async def _execute_dual_search(g_ids):
            lexical_query = self._expand_lexical_query(query)
            return await asyncio.gather(
                self.graphiti_client.search_(query=lexical_query, group_ids=g_ids, config=lexical_config),
                self.graphiti_client.search_(query=query, group_ids=g_ids, config=semantic_config)
            )

        lexical_res, semantic_res = await _execute_dual_search(target_group_ids)

        if not lexical_res.edges and not semantic_res.edges and region:
            target_group_ids = list(known_regions)
            lexical_res, semantic_res = await _execute_dual_search(target_group_ids)
            is_cross_region = True

        # Blend edge scores
        # We index edges by UUID to combine scores
        edge_scores = {}
        edge_objects = {}

        def _process_results(results, weight):
            for i, edge in enumerate(results.edges):
                score = results.edge_reranker_scores[i] if i < len(results.edge_reranker_scores) else 0.0
                if edge.uuid not in edge_scores:
                    edge_scores[edge.uuid] = 0.0
                    edge_objects[edge.uuid] = edge
                edge_scores[edge.uuid] += score * weight

        _process_results(lexical_res, self.weight_config.lexical_weight)
        _process_results(semantic_res, self.weight_config.semantic_weight)

        # Sort combined edges by final blended score descending
        sorted_uuids = sorted(edge_scores.keys(), key=lambda k: edge_scores[k], reverse=True)

        out = []
        for uuid in sorted_uuids:
            edge = edge_objects[uuid]
            score = edge_scores[uuid]
            
            attributes = getattr(edge, "attributes", {}) or {}
            source_document_id = attributes.get("source_document_id", "unknown-document")
            lifecycle_stage = attributes.get("lifecycle_stage", "unknown")
            page_range = attributes.get("page_range", None)
            
            text = getattr(edge, "fact", getattr(edge, "name", "unknown fact"))

            out.append(
                SearchResult(
                    text=text,
                    source_document_id=source_document_id,
                    region=edge.group_id,
                    lifecycle_stage=lifecycle_stage,
                    page_range=page_range,
                    relevance_score=score,
                    is_cross_region=is_cross_region,
                )
            )

        return out
