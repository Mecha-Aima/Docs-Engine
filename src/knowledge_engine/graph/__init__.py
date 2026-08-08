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
