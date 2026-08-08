"""
mcp/server.py  —  DOC-30
==========================
MCP server entry point: extends Graphiti's existing MCP server with the
custom check_feature_exists tool and any other project-specific tools.

DO NOT rebuild Graphiti's built-in MCP tools (search, entity_lookup,
episode management). Import and re-export them, then add the custom tool
on top. The implementation plan (§7) is explicit: "extend rather than
rebuild from scratch."

Owner: teammate assigned to DOC-30.
Epic:  MCP / Deployment (DOC-29 through DOC-34)

Architecture
------------
Graphiti ships its own MCP server: `graphiti_core.mcp`.
This module:
  1. Instantiates the Graphiti client (from config.py)
  2. Creates an MCP Server instance (from `mcp` SDK ≥ 2.0.0)
  3. Registers Graphiti's built-in tools via the standard mcp pattern
  4. Registers this project's custom tools from mcp/tools/
  5. Runs the server with stdio transport (default for MCP clients)
     or SSE if a web transport is configured

Entry point note:
  When the server is run directly (`python -m knowledge_engine.mcp.server`
  or via the CLI script defined in pyproject.toml), it should be
  self-contained: load config, connect to Graphiti, and start serving.
  Keep startup logic synchronous so failures are visible before the
  event loop starts.

mcp ≥ 2.0.0 API note (July 2026 spec update):
  The 2.0.0 SDK reflects the stateless protocol core and header routing
  changes. If you are referencing examples written against mcp 1.x,
  check that the Server and tool registration patterns still apply —
  the API changed meaningfully between 1.x and 2.0.

What does NOT belong here
--------------------------
- check_feature_exists logic  → mcp/tools/check_feature_exists.py
- Graphiti client init        → config.py (import from there)
- Hybrid search logic         → retrieval/search.py

Key references
--------------
- Graphiti MCP server source:
  https://github.com/getzep/graphiti/tree/main/mcp_server
- mcp Python SDK docs: https://github.com/modelcontextprotocol/python-sdk
- Implementation plan §7 (Exposure Layer)
- DOC-30 acceptance criteria
"""

# TODO (DOC-30): implement the server

# Sketch of what the code structure will look like:
#
# from mcp.server import Server           # mcp >= 2.0.0
# from mcp.server.stdio import stdio_server
# from knowledge_engine.config import get_graphiti_client, get_settings
# from knowledge_engine.mcp.tools.check_feature_exists import check_feature_exists_tool
#
# app = Server("knowledge-engine")
#
# # Register custom tools
# app.add_tool(check_feature_exists_tool)
#
# # Register Graphiti's built-in tools — check graphiti_core.mcp for
# # the right import path in the installed version
# # from graphiti_core.mcp import register_graphiti_tools
# # register_graphiti_tools(app, graphiti_client=get_graphiti_client())
#
# async def main():
#     async with stdio_server() as (read_stream, write_stream):
#         await app.run(read_stream, write_stream, app.create_initialization_options())
#
# if __name__ == "__main__":
#     import asyncio
#     asyncio.run(main())
