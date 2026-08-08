"""
Tests — MCP
============
All tests for the mcp/ track (DOC-29 through DOC-34) go in this folder.

Testing strategy
----------------
- Unit tests for check_feature_exists logic — mock KnowledgeSearcher
- Server startup tests — verify the MCP server initialises without errors
- Tool schema tests — verify tool definitions match what MCP clients expect
- Integration tests (full stack) marked @pytest.mark.integration

Suggested test files to create
-------------------------------
  test_check_feature_exists.py   — tests for mcp/tools/ (DOC-31)
    - test_found_in_region_returns_in_region_true()
    - test_not_in_region_triggers_cross_region_search()
    - test_cross_region_note_is_human_readable()
    - test_not_found_anywhere_returns_found_false()
    - test_null_region_searches_all_regions()

  test_server.py                 — tests for mcp/server.py (DOC-30)
    - test_server_registers_check_feature_exists_tool()
    - test_server_starts_without_errors()

Note on mcp 2.0.0 testing
--------------------------
The mcp 2.0.0 SDK may provide test utilities for unit-testing tool handlers
without running a real server. Check the SDK's test helpers before writing
raw mock/stub code for the transport layer.
"""
