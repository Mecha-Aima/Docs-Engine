"""
mcp/tools/check_feature_exists.py  —  DOC-31
==============================================
The single custom MCP tool this project adds on top of Graphiti's built-ins.

This tool is the direct programmatic answer to the failure mode described
in the implementation plan §1:

  "a support agent in Malaysia asks whether a feature exists, and the
   honest answer is in Australia's paperwork"

Instead of requiring the calling agent to chain several generic searches
correctly each time, this one tool handles the full logic:
  1. Search within the specified region
  2. If nothing found, automatically search across all other regions
  3. Return a structured response that names exactly where the feature
     is (or isn't) documented — not just similarity scores

Owner: teammate assigned to DOC-31.
Epic:  MCP / Deployment (DOC-29 through DOC-34)

MCP tool registration
---------------------
This module should export a callable or an object that mcp/server.py
can register with `app.add_tool()`. Check the `mcp` ≥ 2.0.0 SDK for
the preferred way to define a tool with typed input/output schemas.
The most common pattern is a function decorated with @app.tool() or
a Tool object with a JSON schema for the inputs — confirm which the
2.0.0 API uses.

Tool signature (as the calling agent sees it via MCP)
------------------------------------------------------
  Tool name:    check_feature_exists
  Description:  Checks whether a feature or capability is documented
                anywhere in the knowledge base. If not found in the
                specified region, automatically checks all other regions.

  Inputs:
    feature_description: str  — natural language description of the
                                feature to look for (NOT a code or ID;
                                those should go through direct search)
    region: str | None        — ISO-style region code (e.g., "AU", "MY");
                                if None, searches all regions at once

  Output (as JSON/dict):
    found: bool
    in_requested_region: bool
    results: list[SearchResult]   — see retrieval/search.py
    cross_region_note: str | None — human-readable string if results
                                    came from a different region than
                                    requested (e.g., "Not documented
                                    in MY, but found in AU (GL, 2025-03)")

Implementation notes
--------------------
- Import KnowledgeSearcher from retrieval/search.py; do NOT call
  Graphiti directly from here (keep the retrieval abstraction layer)
- The cross_region_note string should be formatted to be immediately
  usable by an LLM agent — not a raw dict, a human-readable sentence

What does NOT belong here
--------------------------
- Other MCP tools (if any are added later, they get their own files
  in mcp/tools/, following this same pattern)
- Search / traversal logic → retrieval/

Key references
--------------
- Implementation plan §7 (check_feature_exists spec)
- mcp Python SDK: https://github.com/modelcontextprotocol/python-sdk
- DOC-31 acceptance criteria
"""


# TODO (DOC-31): implement check_feature_exists as an MCP-registered tool
# See mcp/server.py for how this gets registered.
#
# Pseudocode of the core logic:
#
# async def check_feature_exists(feature_description: str,
#                                region: str | None = None) -> dict:
#     searcher = KnowledgeSearcher(...)   # inject from config
#     results = await searcher.search(feature_description, region=region)
#
#     in_requested_region = any(r.region == region for r in results)
#     cross_region_results = [r for r in results if r.region != region]
#
#     cross_region_note = None
#     if not in_requested_region and cross_region_results:
#         cross_region_note = (
#             f"Not documented in {region}, but found in "
#             f"{cross_region_results[0].region} "
#             f"({cross_region_results[0].lifecycle_stage})"
#         )
#
#     return {
#         "found": bool(results),
#         "in_requested_region": in_requested_region,
#         "results": [r.__dict__ for r in results],
#         "cross_region_note": cross_region_note,
#     }
