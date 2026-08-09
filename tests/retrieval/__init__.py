"""
Tests — Retrieval
==================
All tests for the retrieval/ track (DOC-23 through DOC-28) go in this folder.

Testing strategy
----------------
- Unit tests for weight loading (tuning/) — pure file parsing, no DB
- Unit tests for traversal parameter building (traversal.py) — pure logic
- Unit tests for KnowledgeSearcher (search.py) — mock graphiti_client
- Integration tests (live DB) marked @pytest.mark.integration
- Eval-quality tests are NOT here — those are eval/test_questions.yaml
  evaluated by human review, not pytest assertions

Suggested test files to create
-------------------------------
  test_weights.py        — tests for retrieval/tuning/ (DOC-25)
    - test_weights_load_from_yaml()
    - test_weights_sum_to_one()
    - test_invalid_weight_raises_validation_error()

  test_traversal.py      — tests for retrieval/traversal.py (DOC-26)
    - test_default_hop_limit_is_applied()
    - test_hop_limit_capped_at_max_with_warning()
    - test_build_traversal_params_returns_correct_kwarg_name()

  test_search.py         — tests for retrieval/search.py (DOC-24)
    - test_in_region_search_returns_results()
    - test_no_results_triggers_cross_region_fallback()
    - test_cross_region_results_flagged_correctly()
    - test_search_result_contains_provenance_fields()
"""
