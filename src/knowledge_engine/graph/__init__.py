"""
graph/  —  Epic 2 (DOC-14 through DOC-22)
==========================================
The Knowledge Graph / Mapping layer.

This package owns everything related to how ingested content becomes
structured entities and relationships in the graph, and how the graph
evolves and self-governs as new documents arrive.

Module map
----------
  schema/entities.py  — 8 starting entity type definitions (DOC-17)
  schema/edges.py     — 8 starting edge type definitions   (DOC-18)
  temporal.py         — GL/AGL conflict resolution policy  (DOC-20)
  resolution.py       — cross-region entity identity merge (DOC-21)
  governance.py       — new schema type review log         (DOC-22)

What this package does NOT own
-------------------------------
  The Graphiti client setup → config.py
  Graphiti add_episode() calls → ingestion/pipeline.py
  Search / retrieval → retrieval/

Cross-track dependency note
----------------------------
pipeline.py (ingestion/) imports from graph/schema/ to pass entity_types
to Graphiti's add_episode(). This is the only compile-time cross-track
import. Keep graph/schema/ stable early so ingestion/ can build against it.
"""

from knowledge_engine.graph.governance import ProposedType, TypeReviewLog
from knowledge_engine.graph.mapper import build_episode_kwargs, parse_edge_attributes
from knowledge_engine.graph.resolution import AliasRegistry, resolve_entity
from knowledge_engine.graph.schema import (
    EDGE_TYPE_MAP,
    EDGE_TYPES,
    ENTITY_TYPES,
    get_edge_type_map,
    get_edge_types,
    get_entity_types,
)
from knowledge_engine.graph.temporal import ConflictPolicy, apply_gl_agl_policy

__all__ = [
    "EDGE_TYPES",
    "EDGE_TYPE_MAP",
    "ENTITY_TYPES",
    "AliasRegistry",
    "ConflictPolicy",
    "ProposedType",
    "TypeReviewLog",
    "apply_gl_agl_policy",
    "build_episode_kwargs",
    "get_edge_type_map",
    "get_edge_types",
    "get_entity_types",
    "parse_edge_attributes",
    "resolve_entity",
]
