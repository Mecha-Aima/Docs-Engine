"""
retrieval/traversal.py  —  DOC-26
===================================
Bounded hop-limit logic: enforces a hard cap on graph traversal depth
so search never triggers unbounded multi-hop traversal on a large graph.

The implementation plan (§6 and the context document §Component 4)
explicitly names unbounded traversal as the failure mode to prevent —
"hundreds of hops on a large corpus". This module is the guard.

Owner: DOC-26.
Epic:  Retrieval (DOC-23 through DOC-28)

How this maps onto the real Graphiti API
-----------------------------------------
The original scaffold for this file assumed `graphiti_client.search()` took a
hop/depth keyword argument. Checked against graphiti-core 0.29.3, it does not:

    search(query, center_node_uuid=None, group_ids=None,
           num_results=..., search_filter=None, driver=None)

Traversal depth is `bfs_max_depth`, a field on `EdgeSearchConfig` /
`NodeSearchConfig` inside a `SearchConfig`, which is only reachable through the
lower-level `graphiti.search_(query, config=...)`. So this module takes and
returns a `SearchConfig` rather than a kwargs dict.

Two consequences worth knowing before tuning:

1. `bfs_max_depth` is read ONLY inside `if EdgeSearchMethod.bfs in
   config.search_methods` (graphiti_core/search/search.py). The default
   recipes — including EDGE_HYBRID_SEARCH_RRF and COMBINED_HYBRID_SEARCH_RRF —
   do NOT include the bfs method, so setting bfs_max_depth on them alone is
   silently inert. `apply_hop_limit` therefore enables the bfs method too.
2. Graphiti caps depth at MAX_SEARCH_DEPTH = 3 internally. The scaffold's
   original ceiling of 4 was above that and could not be honoured, so
   MAX_ALLOWED_HOPS is 3.

BFS does not require the caller to supply a starting node: when
`bfs_origin_node_uuids` is None, Graphiti seeds the expansion from the source
nodes of the lexical/semantic hits it already found. Passing a center node
narrows it; omitting one still traverses, bounded.

What belongs here
-----------------
- HopLimitConfig        — default + hard ceiling, validated
- resolve_hop_limit()   — None -> default, over-ceiling -> capped + warned
- apply_hop_limit()     — returns a bounded COPY of a SearchConfig
- DEFAULT_HOP_LIMIT = 2 — starting point per the context document
  ("bounded graph traversal — 1 or 2 hops"); tune against
  eval/test_questions.yaml, trading recall for latency.

What does NOT belong here
--------------------------
- Weight / recipe configuration → retrieval/tuning/   (DOC-25)
- The Graphiti search call      → retrieval/search.py (DOC-24, consumes this)
- MCP tool wrapper              → mcp/tools/          (DOC-31)

Key references
--------------
- Context document §Component 4 ("bounded graph traversal — 1 or 2 hops")
- Implementation plan §6 (retrieval strategy)
- graphiti_core/search/search_config.py (bfs_max_depth)
- graphiti_core/search/search_utils.py  (MAX_SEARCH_DEPTH)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from graphiti_core.search.search_config import (
    EdgeSearchMethod,
    NodeSearchMethod,
    SearchConfig,
)
from graphiti_core.search.search_utils import MAX_SEARCH_DEPTH

logger = logging.getLogger(__name__)

# Start at 2 hops: enough to reach "capability -> document -> region" style
# chains without letting a large corpus fan out. Tune from eval results.
DEFAULT_HOP_LIMIT: int = 2

# Hard ceiling. Graphiti itself will not traverse deeper than MAX_SEARCH_DEPTH,
# so raising this above that value has no effect. Do not raise without
# latency benchmarks from eval/.
MAX_ALLOWED_HOPS: int = MAX_SEARCH_DEPTH

# Floor: 0 would disable traversal entirely, which is a different decision
# (use a non-bfs recipe for that) rather than a "bound".
MIN_HOP_LIMIT: int = 1


@dataclass(frozen=True)
class HopLimitConfig:
    """Traversal bounds. Callers cannot exceed ``max_allowed_hops``."""

    default_hop_limit: int = DEFAULT_HOP_LIMIT
    max_allowed_hops: int = MAX_ALLOWED_HOPS

    def __post_init__(self) -> None:
        if self.max_allowed_hops < MIN_HOP_LIMIT:
            raise ValueError(
                f"max_allowed_hops must be >= {MIN_HOP_LIMIT}, got {self.max_allowed_hops}"
            )
        if self.max_allowed_hops > MAX_SEARCH_DEPTH:
            raise ValueError(
                f"max_allowed_hops={self.max_allowed_hops} exceeds Graphiti's "
                f"MAX_SEARCH_DEPTH={MAX_SEARCH_DEPTH}; deeper values cannot be honoured."
            )
        if not MIN_HOP_LIMIT <= self.default_hop_limit <= self.max_allowed_hops:
            raise ValueError(
                f"default_hop_limit must be between {MIN_HOP_LIMIT} and "
                f"{self.max_allowed_hops}, got {self.default_hop_limit}"
            )


DEFAULT_HOP_LIMIT_CONFIG = HopLimitConfig()


def resolve_hop_limit(
    hop_limit: int | None = None,
    config: HopLimitConfig | None = None,
) -> int:
    """
    Resolve a requested hop limit to a value that is safe to send to Graphiti.

    Args:
        hop_limit: requested depth. ``None`` uses the configured default.
        config: bounds to enforce. Defaults to ``DEFAULT_HOP_LIMIT_CONFIG``.

    Returns:
        A depth within ``[MIN_HOP_LIMIT, config.max_allowed_hops]``.

    Raises:
        TypeError: if ``hop_limit`` is not an int (guards against a bool or a
            str slipping through from config/YAML and being used as a depth).
    """
    bounds = config or DEFAULT_HOP_LIMIT_CONFIG

    if hop_limit is None:
        return bounds.default_hop_limit

    # bool is a subclass of int; True would silently become 1 hop.
    if isinstance(hop_limit, bool) or not isinstance(hop_limit, int):
        raise TypeError(f"hop_limit must be an int or None, got {type(hop_limit).__name__}")

    if hop_limit > bounds.max_allowed_hops:
        logger.warning(
            "Requested hop_limit=%d exceeds max_allowed_hops=%d; capping to %d. "
            "Unbounded traversal is the failure mode this guard exists to prevent.",
            hop_limit,
            bounds.max_allowed_hops,
            bounds.max_allowed_hops,
        )
        return bounds.max_allowed_hops

    if hop_limit < MIN_HOP_LIMIT:
        logger.warning(
            "Requested hop_limit=%d is below the minimum of %d; raising to %d. "
            "To disable traversal, use a search recipe without the bfs method.",
            hop_limit,
            MIN_HOP_LIMIT,
            MIN_HOP_LIMIT,
        )
        return MIN_HOP_LIMIT

    return hop_limit


def apply_hop_limit(
    search_config: SearchConfig,
    hop_limit: int | None = None,
    config: HopLimitConfig | None = None,
    enable_bfs: bool = True,
) -> SearchConfig:
    """
    Return a COPY of ``search_config`` with traversal depth bounded.

    This is the function ``retrieval/search.py`` (DOC-24) calls before handing a
    config to ``graphiti.search_()``.

    Args:
        search_config: a recipe from ``graphiti_core.search.search_config_recipes``
            or a config assembled by ``retrieval/tuning/``.
        hop_limit: requested depth; ``None`` uses the configured default.
        config: bounds to enforce. Defaults to ``DEFAULT_HOP_LIMIT_CONFIG``.
        enable_bfs: add the bfs search method when absent. Leave True — with
            False, ``bfs_max_depth`` is set but Graphiti never reads it, so the
            bound is inert. Set False only to bound a config that already
            includes bfs without adding it to sub-configs that omit it.

    Returns:
        A new ``SearchConfig``. The input is never mutated — recipes are shared
        module-level objects and mutating one leaks into every other caller
        that imported it.
    """
    resolved = resolve_hop_limit(hop_limit, config)

    # Deep copy first: recipes are shared singletons.
    bounded = search_config.model_copy(deep=True)

    if bounded.edge_config is not None:
        if enable_bfs and EdgeSearchMethod.bfs not in bounded.edge_config.search_methods:
            bounded.edge_config.search_methods.append(EdgeSearchMethod.bfs)
        bounded.edge_config.bfs_max_depth = resolved

    if bounded.node_config is not None:
        if enable_bfs and NodeSearchMethod.bfs not in bounded.node_config.search_methods:
            bounded.node_config.search_methods.append(NodeSearchMethod.bfs)
        bounded.node_config.bfs_max_depth = resolved

    if bounded.edge_config is None and bounded.node_config is None:
        # Episode/community-only configs have no traversal stage to bound.
        logger.warning(
            "apply_hop_limit() received a SearchConfig with neither edge_config nor "
            "node_config; no traversal bound was applied."
        )

    logger.debug("Applied hop limit: bfs_max_depth=%d (requested=%s)", resolved, hop_limit)
    return bounded


def describe_traversal(search_config: SearchConfig) -> dict[str, object]:
    """
    Report the traversal state of a config, for eval logs and debugging.

    ``bfs_enabled`` is the field to check when a hop limit appears to have no
    effect: if it is False, Graphiti ignores ``bfs_max_depth`` entirely.
    """
    edge = search_config.edge_config
    node = search_config.node_config
    return {
        "edge_bfs_enabled": bool(edge and EdgeSearchMethod.bfs in edge.search_methods),
        "edge_bfs_max_depth": edge.bfs_max_depth if edge else None,
        "node_bfs_enabled": bool(node and NodeSearchMethod.bfs in node.search_methods),
        "node_bfs_max_depth": node.bfs_max_depth if node else None,
        "limit": search_config.limit,
    }
