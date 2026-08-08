"""
retrieval/tuning/  —  DOC-25
==============================
Lexical vs semantic weighting configuration for Graphiti's hybrid search.

The actual tuning work is empirical: run the hand-written test question
set in eval/test_questions.yaml, inspect ranking quality, adjust weights,
repeat. This folder holds the weight values and the tooling to load them
into KnowledgeSearcher.

Owner: teammate assigned to DOC-25.
Epic:  Retrieval (DOC-23 through DOC-28)

What belongs here
-----------------
weights.yaml (create this file alongside this __init__.py):
  # Default weights — adjust based on eval/test_questions.yaml results
  lexical_weight:  0.5   # BM25 / full-text weight
  semantic_weight: 0.5   # embedding similarity weight
  # Notes:
  #   - Increase lexical_weight for corpora heavy in codes/IDs/part numbers
  #     (enterprise technical docs tend to need lexical > semantic)
  #   - Increase semantic_weight for natural-language-heavy query sets
  #   - These are NOT magic numbers; validate against the test set in eval/

WeightConfig dataclass (define here):
  - lexical_weight: float  (0.0–1.0)
  - semantic_weight: float (0.0–1.0; should sum to 1.0 with lexical)
  - Validation: raise if either < 0.0 or > 1.0, or if sum ≠ 1.0

load_weights(path: Path | None = None) → WeightConfig:
  - Loads from weights.yaml by default
  - Accepts a path override for testing
  - Called by KnowledgeSearcher.__init__() in retrieval/search.py

What does NOT belong here
--------------------------
- Graph traversal hop limit → retrieval/traversal.py
  (hop_limit is not a weight; it lives separately)
- The eval questions       → eval/test_questions.yaml
- Actual Graphiti API calls → retrieval/search.py

Key references
--------------
- Implementation plan §6 (Retrieval tuning — "empirical, not architectural")
- Implementation plan §9 Phase 3 (retrieval tuning + test question set)
- DOC-25 acceptance criteria
"""
