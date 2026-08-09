"""
graph/schema/entities.py  —  DOC-17
=====================================
Pydantic models for each custom entity type passed to Graphiti's
entity_types parameter in add_episode() calls.

See graph/schema/__init__.py for full context and the 8 starting types.

Owner: teammate assigned to DOC-17.

IMPORTANT — DO NOT invent Graphiti internals:
Before writing any code here, read the Graphiti source for the currently
installed version to confirm:
  (a) whether entity types are Pydantic BaseModel subclasses or something
      else (the API has changed between versions)
  (b) what fields are inherited from Graphiti's base EntityNode
  (c) the exact parameter name that add_episode() expects

Run: python -c "import graphiti_core; help(graphiti_core)"
and: python -c "from graphiti_core.nodes import EntityNode; help(EntityNode)"
to inspect what's available before writing code.
"""

# TODO (DOC-17): implement the 8 entity type models
# Keep them generic — no field should be named after a single domain.
