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

    # TODO (DOC-24): Define fields — at minimum:
    #   text: str               — the extracted fact or entity description
    #   source_document_id: str
    #   region: str             — the group_id this came from
    #   lifecycle_stage: str    — "GL" or "AGL"
    #   page_range: tuple[int, int] | None
    #   relevance_score: float
    #   is_cross_region: bool   — True if region != the requested region
    pass


class KnowledgeSearcher:
    """
    Project-level wrapper around Graphiti's hybrid search.

    Inject the Graphiti client from config.py.
    """

    # TODO (DOC-24): implement __init__(self, graphiti_client, weight_config, hop_limit)
    # TODO (DOC-24): implement search(query, region) → list[SearchResult]
    #   Remember: if no in-region results, auto re-query cross-region and
    #   mark results with is_cross_region=True
    pass
