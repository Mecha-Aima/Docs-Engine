"""
graph/schema/  —  DOC-17, DOC-18
===================================
Entity type definitions and edge type definitions that Graphiti will
enforce during open extraction. This is the vocabulary Graphiti uses when
it runs LLM extraction — if a type is listed here, the LLM is guided to
use it; types it surfaces that are NOT here get caught by governance.py.

Owner: teammate assigned to DOC-17 (entity types) and DOC-18 (edge types).
Epic:  Graph/Mapping (DOC-14 through DOC-22)

What belongs here
-----------------
entities.py:
  Define each entity type as a Pydantic BaseModel subclass (this is
  Graphiti's expected format for custom entity types).

  The 8 starting entity types from the implementation plan §5.1 are:
    - Organization
    - Product
    - Capability
    - Process
    - Requirement
    - Policy
    - Document
    - Event

  Each model should carry the domain-agnostic fields that are always
  present (name, description, subtype) plus any type-specific fields.
  DO NOT add automotive-specific field names — keep types generic so
  the same schema works for fintech, manufacturing, etc.

  Example pattern (do NOT copy-paste Graphiti internals blindly; check
  the installed version's EntityType API):

      from pydantic import BaseModel, Field
      from graphiti_core.nodes import EntityNode  # or equivalent

      class Capability(BaseModel):
          name: str
          description: str
          subtype: str | None = Field(
              None,
              description="Domain-specific sub-classification, e.g. "
                          "'safety_feature' or 'financial_module'"
          )

edges.py:
  Define allowed edge/relationship types. Implementation plan §5.1 lists:
    - PART_OF
    - IMPLEMENTS
    - DEPENDS_ON
    - GOVERNED_BY
    - OWNED_BY
    - SUPERSEDES
    - MENTIONED_IN
    - RELATED_TO  ← intentional catch-all; must remain in schema

  Check Graphiti's EdgeType or relation config API for the exact format.

What does NOT belong here
--------------------------
- Temporal conflict logic  → temporal.py
- Cross-region resolution  → resolution.py
- Type governance log      → governance.py

Key references
--------------
- Graphiti custom entity types guide:
  https://help.getzep.com/graphiti (search "entity_types")
- Graphiti recipe for custom types:
  https://github.com/getzep/graphiti/tree/main/examples
- Implementation plan §5.1, §5.2
- DOC-17, DOC-18 acceptance criteria
"""
