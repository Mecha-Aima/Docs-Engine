"""
Tests — Graph
=============
All tests for the graph/ track (DOC-14 through DOC-22) go in this folder.

Testing strategy
----------------
- Unit tests for schema types (entities.py, edges.py) — no DB needed
- Unit tests for conflict policy logic (temporal.py) — mock Graphiti edges
- Unit tests for alias registry (resolution.py) — pure dictionary logic
- Unit tests for governance log CRUD (governance.py) — use a temp file
- Integration tests that need a live DB should be marked with
  @pytest.mark.integration and skipped in CI unless a real DB is available
  (the CI yml runs graph tests without a DB service until DOC-16 is set up)

Suggested test files to create
-------------------------------
  test_entities.py       — tests for graph/schema/entities.py (DOC-17)
    - test_all_eight_entity_types_are_defined()
    - test_entity_type_names_are_domain_agnostic()
    - test_capability_has_subtype_field()

  test_edges.py          — tests for graph/schema/edges.py (DOC-18)
    - test_all_eight_edge_types_are_defined()
    - test_related_to_is_in_schema()  # catch-all must not be removed

  test_temporal.py       — tests for graph/temporal.py (DOC-20)
    - test_dispute_policy_marks_gl_fact_as_disputed()
    - test_supersede_policy_closes_gl_edge_validity()
    - test_defer_policy_holds_for_human_review()

  test_resolution.py     — tests for graph/resolution.py (DOC-21)
    - test_exact_alias_match_returns_canonical_name()
    - test_unknown_name_returns_none()  # no auto-merge below threshold
    - test_alias_registry_loads_from_yaml()

  test_governance.py     — tests for graph/governance.py (DOC-22)
    - test_proposed_type_is_logged_to_jsonl()
    - test_approve_sets_status_to_approved()
    - test_reject_records_reviewer_note()
    - test_list_pending_returns_only_pending()
"""
