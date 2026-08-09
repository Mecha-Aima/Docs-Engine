"""
retrieval/traversal.py  —  DOC-26
===================================
Bounded hop-limit logic: enforces a hard cap on graph traversal depth
so search never triggers unbounded multi-hop traversal on a large graph.

The implementation plan (§6 and the context document §Component 4)
explicitly names unbounded traversal as the failure mode to prevent —
"hundreds of hops on a large corpus". This module is the guard.

Owner: teammate assigned to DOC-26.
Epic:  Retrieval (DOC-23 through DOC-28)

What belongs here
-----------------
- HopLimitConfig dataclass:
    - default_hop_limit: int    — used when the caller doesn't specify
    - max_allowed_hops: int     — hard ceiling; callers CANNOT exceed this
      (enforced in build_traversal_params())

- build_traversal_params(hop_limit: int | None = None) → dict:
    Returns the Graphiti search kwargs that control traversal depth.
    - If hop_limit is None: use default_hop_limit from config
    - If hop_limit > max_allowed_hops: log a warning and cap to max
    - Returns a dict suitable to **unpack into graphiti_client.search()
      (check Graphiti's search API for the exact traversal kwarg name;
       it may be `num_hops`, `max_depth`, or similar)

- DEFAULT_HOP_LIMIT: int = 2   ← start here; tune up or down based on
  retrieval quality vs latency measurements from eval/test_questions.yaml
  The implementation plan notes retrieval should be "fast and predictable"
  — 2 hops is the recommended starting point from the context document.

What does NOT belong here
--------------------------
- Weight configuration      → retrieval/tuning/
- Graphiti search call      → retrieval/search.py (which uses this module)
- MCP tool wrapper          → mcp/tools/

Key references
--------------
- Context document §Component 4 ("bounded graph traversal — 1 or 2 hops")
- Implementation plan §6 (retrieval strategy)
- DOC-26 acceptance criteria
"""

from typing import Any

DEFAULT_HOP_LIMIT: int = 2
MAX_ALLOWED_HOPS: int = 4  # hard ceiling; do not raise without benchmarking


def build_traversal_params(hop_limit: int | None = None) -> dict[str, Any]:
    """
    Build Graphiti search kwargs for bounded traversal.

    Args:
        hop_limit: number of hops; if None uses DEFAULT_HOP_LIMIT;
                   if above MAX_ALLOWED_HOPS, capped with a warning.

    Returns:
        dict of kwargs to pass to graphiti_client.search()
    """
    # TODO (DOC-26): implement
    # 1. Resolve hop_limit (None → default, > max → cap + warn)
    # 2. Map the resolved int to the correct Graphiti kwarg name
    #    (inspect graphiti_client.search() signature to confirm the param name)
    # 3. Return the dict
    raise NotImplementedError
