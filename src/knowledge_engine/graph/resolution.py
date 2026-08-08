"""
graph/resolution.py  —  DOC-21
================================
Cross-region entity resolution: detects and merges graph nodes that
represent the same real-world feature/entity despite using different
names or phrasings across regional documents.

This is described in the implementation plan as "the hardest problem in
this project" (§5.5) — do not underestimate the edge cases.

Owner: teammate assigned to DOC-21.
Epic:  Graph/Mapping (DOC-14 through DOC-22)

What belongs here
-----------------
- AliasRegistry: a curated dictionary mapping known synonyms to their
  canonical entity name. Seeded manually from known regional naming
  differences. Example:
      "collision avoidance module" → "proximity_sensor_capability"
      "obstacle detection system"  → "proximity_sensor_capability"
  This should be loaded from a YAML or JSON file (not hard-coded in
  Python) so non-engineers can add aliases without touching code.
  Suggested path: graph/aliases.yaml

- resolve_entity(candidate_name: str, entity_type: str) -> str | None
    Returns the canonical entity name if a match is found in the alias
    registry, or None to fall through to Graphiti's default semantic
    similarity resolution.

- merge_review_queue: a lightweight store (can be a plain JSON file
  initially, upgradable to a DB table later) that logs candidate merges
  below the confidence threshold for human review.
  See also governance.py — the review queue there is for schema types;
  this one is for entity identity merges.

Resolution strategy (from implementation plan §5.5)
----------------------------------------------------
Priority order:
  1. Exact alias match in AliasRegistry       → merge immediately
  2. Graphiti's built-in semantic similarity  → merge if above threshold
  3. Below threshold                          → log to merge_review_queue,
                                                do NOT merge automatically
                                                (false merges are worse than
                                                missed merges for a
                                                support-facing tool)

Threshold calibration note:
  The default semantic similarity threshold in Graphiti may be too
  aggressive for cross-region entity resolution. Tune it on real
  cross-region data during Phase 2 before relying on automatic merges.

What does NOT belong here
--------------------------
- GL/AGL temporal conflict handling → temporal.py
- Schema type governance            → governance.py

Key references
--------------
- Implementation plan §5.5 (Cross-region entity resolution)
- DOC-21 acceptance criteria
"""


# ---------------------------------------------------------------------------
# TODO (DOC-21): Implement AliasRegistry
# ---------------------------------------------------------------------------
# Load from graph/aliases.yaml (create that file too — start with an
# empty YAML dict and add real aliases once you have real document names).
# ---------------------------------------------------------------------------


class AliasRegistry:
    """Curated synonym → canonical name map for cross-region entity resolution."""

    # TODO (DOC-21): implement load_from_yaml(), lookup(), add_alias()
    pass


# ---------------------------------------------------------------------------
# TODO (DOC-21): Implement resolve_entity()
# ---------------------------------------------------------------------------


def resolve_entity(candidate_name: str, entity_type: str) -> str | None:
    """
    Attempt to resolve a candidate entity name to a canonical name.

    Returns None if no confident match is found (do NOT merge automatically).
    """
    # TODO (DOC-21): implement alias lookup → semantic fallback → None
    raise NotImplementedError
