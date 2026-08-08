"""
graph/temporal.py  —  DOC-20
==============================
GL/AGL conflict policy: decides what Graphiti does when an AGL episode
contradicts an existing GL fact, rather than simply extending it.

Graphiti handles temporal supersession automatically for straightforward
updates (a newer fact overwrites an older one's validity window). This
module handles the edge case that the implementation plan calls out
explicitly: a *genuine conflict* between GL and AGL facts about the
same entity/capability, where "later wins" is not enough.

Owner: teammate assigned to DOC-20.
Epic:  Graph/Mapping (DOC-14 through DOC-22)

What belongs here
-----------------
- ConflictPolicy enum: SUPERSEDE | DISPUTE | DEFER
    - SUPERSEDE: AGL fact closes the GL fact's validity window (Graphiti
      default — do nothing special, just let it happen)
    - DISPUTE: AGL fact is added, GL fact is marked with
      `disputed=True` property but kept visible; both appear when queried
    - DEFER: flag the pair for human review before either is promoted
      to the live graph (conservative, good for high-stakes facts)

- apply_gl_agl_policy(gl_edge, agl_edge, policy=ConflictPolicy.DISPUTE)
    Called from the graph ingestion path (NOT from pipeline.py — this
    is a graph-layer concern) after Graphiti has extracted an AGL episode
    and identified a contradiction with an existing GL edge.

- The default policy is DISPUTE (implementation plan §5.4):
    "an AGL fact supersedes a conflicting GL fact by default, but the
     superseded GL fact is marked 'disputed' rather than silently closed"
    This is a starting default — validate it against real conflicting
    documents in Phase 2 and adjust if needed.

Implementation note — how to detect a GL/AGL conflict
-------------------------------------------------------
Graphiti surfaces contradictions through its own invalidation callback.
Check whether the installed version exposes a hook (e.g., an
on_edge_invalidation callback or similar); if not, the detection logic
may need to run as a post-ingestion graph query that compares edge
validity windows across lifecycle_stage properties.

What does NOT belong here
--------------------------
- Cross-region entity resolution (separate problem) → resolution.py
- Schema type governance                            → governance.py

Key references
--------------
- Graphiti temporal edge management:
  https://help.getzep.com/graphiti (search "temporal")
- Implementation plan §5.4 (GL/AGL conflict rule)
- DOC-20 acceptance criteria
"""

from enum import Enum


class ConflictPolicy(Enum):
    """
    Controls what happens when an AGL episode contradicts a GL fact.
    See module docstring for details.
    """

    SUPERSEDE = "supersede"  # Let Graphiti's default temporal logic handle it
    DISPUTE = "dispute"  # Mark GL fact as disputed, keep both visible
    DEFER = "defer"  # Hold for human review before promoting either


# TODO (DOC-20): Implement apply_gl_agl_policy()
# This function is called when a contradiction between a GL and AGL edge
# is detected. It should mutate the graph state according to the chosen
# policy without breaking Graphiti's temporal index.


def apply_gl_agl_policy(
    # TODO (DOC-20): define the argument types once graph/schema/ types
    # are stable. Likely: gl_edge: EntityEdge, agl_edge: EntityEdge
    policy: ConflictPolicy = ConflictPolicy.DISPUTE,
) -> None:
    """
    Apply the configured GL/AGL conflict policy to a detected contradiction.
    """
    # TODO (DOC-20): implement per ConflictPolicy branch
    raise NotImplementedError
