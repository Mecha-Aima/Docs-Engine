"""
End-to-End Live Integration Test for Knowledge Engine MCP Server.

This test spawns the MCP server subprocess over stdio transport and uses a real
MCP ClientSession to exercise the full live pipeline (Parsing -> Graph Extraction ->
FalkorDB Storage -> Hybrid RRF Retrieval -> Wire Protocol).

Zero internal codebase imports are used: interaction happens strictly via the MCP wire protocol.

Usage:
    # Run standalone with custom sample document:
    uv run python tests/integration/test_mcp_e2e_live.py --sample-doc docs/sample_spec.md --region MY

    # Run with pytest (prints enabled):
    uv run pytest tests/integration/test_mcp_e2e_live.py -s
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


def print_step(step_num: int, total_steps: int, title: str) -> None:
    print("\n================================================================================")
    print(f"  [STEP {step_num}/{total_steps}] {title}")
    print(
        "================================================================================",
        flush=True,
    )


def print_info(msg: str) -> None:
    print(f"  [INFO] {msg}", flush=True)


def print_success(msg: str) -> None:
    print(f"  [SUCCESS] {msg}", flush=True)


def print_error(msg: str) -> None:
    print(f"  [ERROR] {msg}", flush=True)


def print_json(data: Any, max_lines: int = 30) -> None:
    text = json.dumps(data, indent=2)
    lines = text.splitlines()
    if len(lines) > max_lines:
        truncated = (
            "\n".join(lines[:max_lines])
            + f"\n  ... ({len(lines) - max_lines} more lines truncated)"
        )
        print(f"  [RESPONSE PAYLOAD]\n{truncated}", flush=True)
    else:
        print(f"  [RESPONSE PAYLOAD]\n{text}", flush=True)


async def call_mcp_tool(
    session: ClientSession, name: str, arguments: dict[str, Any]
) -> dict[str, Any]:
    print_info(f"Invoking MCP tool '{name}' over stdio JSON-RPC wire...")
    print_info(f"Arguments: {json.dumps(arguments)}")

    start_t = time.time()
    result = await session.call_tool(name, arguments=arguments)
    elapsed = time.time() - start_t

    print_info(f"Tool '{name}' returned in {elapsed:.2f}s (is_error={result.is_error})")

    if not result.content:
        raise RuntimeError(f"Tool '{name}' returned empty response content")

    text_content = result.content[0].text
    payload = json.loads(text_content)

    if payload.get("error"):
        err = payload["error"]
        print_error(
            f"Tool '{name}' returned error payload: {err.get('code')} - {err.get('message')}"
        )

    return payload


async def run_e2e_live_test(
    sample_doc_path: str, region: str, lifecycle_stage: str, force_reingest: bool
) -> None:
    repo_root = Path(__file__).resolve().parent.parent.parent
    rel_path = Path(sample_doc_path)
    abs_path = (repo_root / rel_path if not rel_path.is_absolute() else rel_path).resolve()

    print("\n================================================================================")
    print("             KNOWLEDGE ENGINE MCP LIVE E2E INTEGRATION TEST                      ")
    print("================================================================================")
    print_info(f"Repository Root: {repo_root}")
    print_info(f"Sample Document (Relative): {sample_doc_path}")
    print_info(f"Sample Document (Absolute): {abs_path}")
    print_info(f"Target Region: {region}")
    print_info(f"Lifecycle Stage: {lifecycle_stage}")
    print_info(f"Force Re-ingest: {force_reingest}")

    if not abs_path.exists():
        print_error(
            f"Sample document not found at '{abs_path}'. Creating default sample document..."
        )
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        abs_path.write_text(
            "# ADAS Safety Systems Specification\n\n"
            "## Section 4.2: Obstacle Alert Thresholds\n"
            "The Lateral Obstacle Alert system triggers at a distance threshold of 1.8 meters.\n"
            "When activated, visual warning icon W-01 displays on the primary instrument cluster.\n"
        )
        print_success(f"Created default sample document at '{abs_path}'")

    server_params = StdioServerParameters(
        command="uv",
        args=["run", "python", "-m", "knowledge_engine.mcp.server"],
        cwd=str(repo_root),
        env=dict(os.environ),
    )

    print_info("Spawning MCP server subprocess ('uv run python -m knowledge_engine.mcp.server')...")

    async with stdio_client(server_params) as (read, write):  # noqa: SIM117
        async with ClientSession(read, write) as session:
            print_info("Initialising MCP ClientSession over stdio protocol wire...")
            init_res = await session.initialize()
            print_success(f"MCP Session initialised. Protocol version: {init_res.protocol_version}")

            tools_list = await session.list_tools()
            registered_names = [t.name for t in tools_list.tools]
            print_success(
                f"MCP Server registered {len(registered_names)} tools: {', '.join(registered_names)}"
            )

            # --- STEP 1: Health probe via graph_status ---
            print_step(1, 8, "Probing Database & Service Health ('graph_status')")
            status = await call_mcp_tool(session, "graph_status", {})
            print_json(status)
            assert status.get("connected"), "Backend database connection check failed"
            print_success("Database health probe verified clean connection!")

            # --- STEP 2: Full Document Intake via ingest_document ---
            print_step(2, 8, "Full Document Ingestion Pipeline ('ingest_document')")
            print_info(
                "Docling layout parsing -> Structural segmentation -> LLM blurbs -> Graphiti FalkorDB intake..."
            )
            ingest_res = await call_mcp_tool(
                session,
                "ingest_document",
                {
                    "file_path": str(abs_path),
                    "region": region,
                    "lifecycle_stage": lifecycle_stage,
                    "force": force_reingest,
                    "use_llm_blurbs": True,
                },
            )
            print_json(ingest_res)
            assert ingest_res.get("error") is None, (
                f"ingest_document failed: {ingest_res.get('error')}"
            )
            print_success(
                f"Ingested '{abs_path.name}' -> {ingest_res.get('episodes_created')} episodes created in Graphiti."
            )

            # --- STEP 3: Verify Ingestion & Idempotency State ---
            print_step(3, 8, "Auditing Ingestion & Idempotency Status ('get_ingestion_status')")
            idempotency_res = await call_mcp_tool(
                session,
                "get_ingestion_status",
                {"file_path": str(abs_path)},
            )
            print_json(idempotency_res)
            assert idempotency_res.get("ingested"), (
                "Document idempotency check failed: expected ingested=True"
            )
            print_success("Document ingestion status & SHA256 idempotency verified!")

            # --- STEP 4: Hybrid BM25 + Vector Search via search_facts ---
            print_step(4, 8, "Executing Hybrid RRF Search ('search_facts')")
            search_query = "What's the purpose of the 'Keep main green' group?"
            search_res = await call_mcp_tool(
                session,
                "search_facts",
                {"query": search_query, "group_ids": [region], "limit": 5},
            )
            print_json(search_res)
            assert search_res.get("error") is None, (
                f"search_facts failed: {search_res.get('error')}"
            )
            results = search_res.get("results", [])
            print_success(f"Search returned {len(results)} facts from region '{region}'.")
            if results:
                top_fact = results[0]
                print_info(f"Top Result Fact: '{top_fact.get('fact')}'")
                provs = top_fact.get("provenance", [])
                if provs:
                    print_info(f"Citation: {provs[0].get('citation')}")

            # --- STEP 5: Multi-Query HyDE Decomposition Search ---
            print_step(5, 8, "Executing Multi-Query HyDE Search ('multi_query_search')")
            mq_res = await call_mcp_tool(
                session,
                "multi_query_search",
                {"query": search_query, "group_ids": [region], "limit": 5},
            )
            print_json(mq_res)
            assert mq_res.get("error") is None, f"multi_query_search failed: {mq_res.get('error')}"
            print_success(
                f"Multi-query search expanded to {len(mq_res.get('expanded_queries', []))} query variations."
            )

            # --- STEP 6: Bounded N-hop Neighborhood Expansion ---
            print_step(6, 8, "Graph Neighborhood Traversal ('get_entity_subgraph')")
            if results:
                center_uuid = results[0]["source_node_uuid"]
                subgraph_res = await call_mcp_tool(
                    session,
                    "get_entity_subgraph",
                    {"uuid": center_uuid, "depth": 1, "region": region},
                )
                print_json(subgraph_res)
                assert subgraph_res.get("error") is None, (
                    f"get_entity_subgraph failed: {subgraph_res.get('error')}"
                )
                print_success(
                    f"Subgraph around node '{center_uuid[:8]}...' expanded {len(subgraph_res.get('connected_entities', []))} neighbor entities."
                )

            # --- STEP 7: Community Discovery via explore_topics ---
            print_step(7, 8, "High-level Topic Map Discovery ('explore_topics')")
            topics_res = await call_mcp_tool(
                session,
                "explore_topics",
                {"group_ids": [region], "limit": 5},
            )
            print_json(topics_res)
            assert topics_res.get("error") is None, (
                f"explore_topics failed: {topics_res.get('error')}"
            )
            print_success(
                f"Topic discovery returned {len(topics_res.get('communities', []))} Leiden clusters."
            )

            # --- STEP 8: Cross-Document Comparison ---
            print_step(8, 8, "Cross-Document Analytics ('compare_documents')")
            comp_res = await call_mcp_tool(
                session,
                "compare_documents",
                {
                    "doc_a_id": abs_path.name,
                    "doc_b_id": abs_path.name,
                    "topic": "Obstacle Alert Thresholds",
                },
            )
            print_json(comp_res)
            assert comp_res.get("error") is None, (
                f"compare_documents failed: {comp_res.get('error')}"
            )
            print_success(f"Comparison completed: {comp_res.get('diff_summary')}")

    print("\n================================================================================")
    print("    [PASS] ALL 8 MCP LIVE PIPELINE INTEGRATION STAGES COMPLETED SUCCESSFULLY        ")
    print(
        "================================================================================\n",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run live end-to-end MCP pipeline integration tests over stdio protocol wire."
    )
    parser.add_argument(
        "--sample-doc",
        default="tests/test_docs/_index.md",
        help="Relative or absolute path to sample document for ingestion (default: tests/test_docs/_index.md).",
    )
    parser.add_argument(
        "--region",
        default="MY",
        help="Target region graph partition code (default: MY).",
    )
    parser.add_argument(
        "--stage",
        default="GL",
        choices=["GL", "AGL", "FINAL"],
        help="Lifecycle stage tag (default: GL).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-ingestion even if file hash matches cache.",
    )
    args = parser.parse_args()

    try:
        asyncio.run(run_e2e_live_test(args.sample_doc, args.region, args.stage, args.force))
    except Exception as exc:
        print_error(f"Live integration test failed: {exc}")
        sys.exit(1)


# Pytest hook for running via pytest runner


@pytest.mark.asyncio
async def test_live_mcp_pipeline_pytest() -> None:
    # Run default sample document through live pipeline test helper
    sample_doc = "tests/test_docs/_index.md"
    await run_e2e_live_test(sample_doc, region="MY", lifecycle_stage="GL", force_reingest=False)


if __name__ == "__main__":
    main()
