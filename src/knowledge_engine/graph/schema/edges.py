"""
graph/schema/edges.py  —  DOC-18
==================================
Edge/relationship type definitions for Graphiti's relation extraction.

See graph/schema/__init__.py for full context and the 8 starting edge types.

Owner: teammate assigned to DOC-18.

The 8 edge types to define (implementation plan §5.1):
  PART_OF, IMPLEMENTS, DEPENDS_ON, GOVERNED_BY,
  OWNED_BY, SUPERSEDES, MENTIONED_IN, RELATED_TO

IMPORTANT — keep RELATED_TO in the schema:
  It is an intentional catch-all for relationships that don't fit the
  typed vocabulary. Do not remove it. Without it, forced misclassification
  produces incorrect graph structure that is hard to fix later.

IMPORTANT — check the installed Graphiti version's edge type API:
  Run: python -c "from graphiti_core.edges import EntityEdge; help(EntityEdge)"
  The edge type definition format may be a simple Enum, a string literal
  set, or a Pydantic model depending on the version.
"""

# TODO (DOC-18): implement the 8 edge type definitions
