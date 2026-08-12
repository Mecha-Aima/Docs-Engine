"""
Contract tests for the MCP server surface (mcp/server.py, mcp/contract.py).

These assert on the tool surface a client actually sees over the protocol —
names, schemas, and the promise that no fact-bearing result type can be
returned without provenance. They need no database: `list_tools()` does not
enter the lifespan.
"""

from __future__ import annotations

import pytest

from knowledge_engine.mcp.contract import (
    RETRYABLE_CODES,
    EntityResult,
    EpisodeResult,
    ErrorCode,
    FactResult,
    SearchFactsResponse,
    ToolError,
    make_error,
)
from knowledge_engine.mcp.server import mcp

EXPECTED_TOOLS = {
    "search_facts",
    "search_entities",
    "get_entity",
    "list_episodes",
    "add_episode",
    "delete_episode",
    "graph_status",
    "ingest_document",
    "delete_document",
    "get_ingestion_status",
    "get_entity_subgraph",
    "multi_query_search",
    "compare_documents",
    "explore_topics",
    "trace_fact_history",
}


async def test_all_expected_tools_are_registered() -> None:
    names = {tool.name for tool in await mcp.list_tools()}
    assert names == EXPECTED_TOOLS


async def test_every_tool_has_a_description_for_the_calling_agent() -> None:
    for tool in await mcp.list_tools():
        assert tool.description, f"{tool.name} has no description"
        assert len(tool.description) > 40, f"{tool.name} description is too thin to be useful"


async def test_every_tool_exposes_a_structured_output_schema() -> None:
    # Without this, clients get an opaque text blob and cannot read `error`.
    for tool in await mcp.list_tools():
        assert tool.output_schema is not None, f"{tool.name} has no output schema"


async def test_search_facts_accepts_the_documented_arguments() -> None:
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    schema = tools["search_facts"].input_schema

    assert set(schema["required"]) == {"query"}
    assert {
        "query",
        "group_ids",
        "limit",
        "center_node_uuid",
        "include_superseded",
    } <= set(schema["properties"])


async def test_add_episode_requires_full_provenance() -> None:
    # The point of the write tool: you cannot put a fact in the graph without
    # saying where it came from. Region and source doc provenance are mandatory.
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    required = set(tools["add_episode"].input_schema["required"])

    assert {
        "content",
        "region",
        "source_document_id",
        "source_filename",
    } <= required
    assert "lifecycle_stage" not in required


async def test_lifecycle_stage_is_optional_in_add_episode() -> None:
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    props = tools["add_episode"].input_schema["properties"]
    assert "lifecycle_stage" in props
    assert "source_context" in props


@pytest.mark.parametrize("model", [FactResult, EntityResult, EpisodeResult])
def test_no_fact_bearing_result_can_omit_provenance(model: type) -> None:
    assert "provenance" in model.model_fields


def test_retryable_flag_is_derived_from_the_code() -> None:
    assert make_error(ErrorCode.BACKEND_UNAVAILABLE, "down").retryable
    assert make_error(ErrorCode.UPSTREAM_MODEL_ERROR, "429").retryable
    assert not make_error(ErrorCode.INVALID_ARGUMENT, "bad").retryable
    assert not make_error(ErrorCode.NOT_FOUND, "missing").retryable
    assert {ErrorCode.BACKEND_UNAVAILABLE, ErrorCode.UPSTREAM_MODEL_ERROR} == RETRYABLE_CODES


def test_a_response_is_ok_only_when_there_is_no_error() -> None:
    assert SearchFactsResponse().ok
    assert not SearchFactsResponse(
        error=ToolError(code=ErrorCode.INTERNAL_ERROR, message="boom")
    ).ok
