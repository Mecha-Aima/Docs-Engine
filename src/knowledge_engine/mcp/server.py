"""
mcp/server.py  —  DOC-30
==========================
MCP server entry point: exposes the knowledge graph (search, entity lookup,
episode management) as MCP tools.

Run it with:
    uv run python -m knowledge_engine.mcp.server                # stdio
    uv run python -m knowledge_engine.mcp.server --transport streamable-http

A correction to the original plan (§7: "extend Graphiti's existing MCP server")
-------------------------------------------------------------------------------
Graphiti's MCP server is NOT importable. It ships in the GitHub repo as a
standalone application under `mcp_server/` (its own pyproject, its own
entrypoint) and is not part of the `graphiti-core` PyPI distribution:

    $ ls .venv/Lib/site-packages/graphiti_core/
    ... driver/ edges.py embedder/ graphiti.py llm_client/ nodes.py search/ ...
    # there is no mcp/ package

So `from graphiti_core.mcp import register_graphiti_tools` — the shape the
scaffold sketched — cannot work. The two real options were to vendor their
`mcp_server/` directory, or to build the same tool surface directly on
`graphiti-core`. This module does the latter, because:

  - their tools (`add_memory`, `search_memory_nodes`, `search_memory_facts`)
    return facts as bare strings with no source attribution — the one thing
    this project cannot do without (implementation plan §2, §4);
  - they hard-code their own settings/env handling, which would fight
    `config.py`;
  - the tool bodies themselves are thin wrappers over `graphiti.search_()`
    and `graphiti.add_episode()`. The actual work is the provenance join in
    `handlers.py`, which their server does not do at all.

Vendoring stays the fallback if we later need their exact tool names for
compatibility with an existing client; the handlers here would slot straight
in underneath.

Structure
---------
    contract.py   typed inputs/outputs + error taxonomy   (DOC-29)
    handlers.py   logic; pure async functions over a Graphiti client
    server.py     this file — transport, lifespan, and registration only

That split is why `handlers.py` is testable with a fake client and no MCP
session.

mcp 2.0.0 note: the ergonomic server class is `mcp.server.mcpserver.MCPServer`
(what 1.x called `FastMCP`). Tool JSON Schemas are generated from the type
annotations below, so the models in `contract.py` are literally what clients
see.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer

from knowledge_engine import config as ke_config
from knowledge_engine.mcp import handlers
from knowledge_engine.mcp.contract import (
    AddEpisodeResponse,
    CompareDocumentsResponse,
    DeleteDocumentResponse,
    DeleteEpisodeResponse,
    ErrorCode,
    ExploreTopicsResponse,
    GetEntityResponse,
    GetEntitySubgraphResponse,
    GetIngestionStatusResponse,
    GraphStatusResponse,
    IngestDocumentResponse,
    ListEpisodesResponse,
    MultiQuerySearchResponse,
    SearchEntitiesResponse,
    SearchFactsResponse,
    TraceFactHistoryResponse,
    make_error,
)
from knowledge_engine.mcp.provenance import Provenance

logger = logging.getLogger(__name__)

SERVER_NAME = "knowledge-engine"
SERVER_VERSION = "0.1.0"

INSTRUCTIONS = """\
Multi-region enterprise knowledge graph.

Knowledge is partitioned by region (the `group_ids` argument). Omitting
`group_ids` searches every region at once — that is how you answer "is this
documented anywhere in the company?" when a region's own documentation is
silent.

Every fact and entity comes back with `provenance`: the source document,
region, lifecycle stage (GL = at launch, AGL = after launch), and section.
Quote the `citation` string when reporting an answer; never state a fact
from this graph without it.

Facts carry a validity window. By default superseded facts are hidden; pass
`include_superseded=true` to see what an earlier document said before a
later one replaced it.

Tools never raise. On failure they return an `error` object with a `code`
and a `retryable` flag — check `error` before reading `results`.
"""


# ---------------------------------------------------------------------------
# Lifespan: one Graphiti client for the process
# ---------------------------------------------------------------------------


@dataclass
class AppContext:
    """Resources shared by every tool invocation."""

    graphiti: Any
    known_regions: list[str]


_app_context: AppContext | None = None


def get_app_context() -> AppContext:
    """
    Return the live AppContext.

    Tools reach for this rather than taking an MCP `Context` parameter,
    which keeps their signatures free of transport types — the generated
    JSON Schema then contains only real, caller-supplied arguments.
    """
    if _app_context is None:
        raise RuntimeError(
            "MCP server context is not initialised. The server lifespan did not run — "
            "call one of the run_* helpers rather than invoking tools directly."
        )
    return _app_context


@asynccontextmanager
async def lifespan(_server: MCPServer) -> AsyncIterator[AppContext]:
    """
    Connect to the graph on startup, close on shutdown.

    Indices must exist before the first query — the BM25 half of hybrid
    search depends on full-text indices that a fresh database does not have,
    and without them the lexical leg silently returns nothing. `ensure_indices`
    handles that (and the FalkorDB double-build race; see its docstring).
    """
    global _app_context

    settings = ke_config.get_settings()
    graphiti = ke_config.get_graphiti_client()

    logger.info(
        "Connecting to %s graph backend; known regions: %s",
        settings.graph_backend,
        ", ".join(settings.known_regions) or "(none configured)",
    )

    await ke_config.ensure_indices(graphiti)

    _app_context = AppContext(graphiti=graphiti, known_regions=list(settings.known_regions))
    try:
        yield _app_context
    finally:
        _app_context = None
        # Region routing caches one cloned FalkorDriver per region, and each
        # clone's constructor leaves a fire-and-forget index-build task behind.
        # Let any still in flight settle before the shared connection goes
        # away, or shutdown prints tracebacks that look like a crash.
        #
        # Only these tasks — gathering asyncio.all_tasks() here would include
        # the server's own transport tasks, which never finish, and hang the
        # shutdown for good.
        region_drivers = graphiti.__dict__.get("_ke_region_drivers", {})
        init_tasks = [
            task
            for driver in region_drivers.values()
            if (task := getattr(driver, "_init_task", None)) is not None and not task.done()
        ]
        if init_tasks:
            await asyncio.gather(*init_tasks, return_exceptions=True)

        await graphiti.close()
        logger.info("Graph connection closed.")


# ---------------------------------------------------------------------------
# Server + tools
# ---------------------------------------------------------------------------

mcp = MCPServer(
    name=SERVER_NAME,
    version=SERVER_VERSION,
    instructions=INSTRUCTIONS,
    lifespan=lifespan,
)


@mcp.tool(
    title="Search facts",
    description=(
        "Hybrid keyword + semantic + graph search over relationships in the knowledge "
        "graph. Returns facts with full provenance (source document, region, lifecycle "
        "stage) and their validity window. This is the default tool for 'what do we "
        "know about X'. Omit group_ids to search every region at once."
    ),
)
async def search_facts(
    query: str,
    group_ids: list[str] | None = None,
    limit: int = 10,
    center_node_uuid: str | None = None,
    include_superseded: bool = False,
) -> SearchFactsResponse:
    ctx = get_app_context()
    return await handlers.search_facts(
        ctx.graphiti,
        query=query,
        group_ids=group_ids,
        limit=limit,
        center_node_uuid=center_node_uuid,
        include_superseded=include_superseded,
        known_regions=ctx.known_regions,
    )


@mcp.tool(
    title="Search entities",
    description=(
        "Hybrid search over entities (products, capabilities, processes, policies, "
        "documents...). Use when you need to find the thing itself rather than "
        "statements about it — for example to get a UUID to pass as center_node_uuid. "
        "Optionally filter by entity type with entity_labels."
    ),
)
async def search_entities(
    query: str,
    group_ids: list[str] | None = None,
    limit: int = 10,
    entity_labels: list[str] | None = None,
) -> SearchEntitiesResponse:
    ctx = get_app_context()
    return await handlers.search_entities(
        ctx.graphiti,
        query=query,
        group_ids=group_ids,
        limit=limit,
        entity_labels=entity_labels,
        known_regions=ctx.known_regions,
    )


@mcp.tool(
    title="Get entity",
    description=(
        "Fetch one entity by UUID together with the relationships attached to it, "
        "newest first. Use after search_entities to expand a specific result. Pass "
        "the region from the search result to make the lookup direct; omitting it "
        "searches every region."
    ),
)
async def get_entity(
    uuid: str,
    region: str | None = None,
    include_facts: bool = True,
    include_superseded: bool = False,
) -> GetEntityResponse:
    ctx = get_app_context()
    return await handlers.get_entity(
        ctx.graphiti,
        uuid=uuid,
        region=region,
        include_facts=include_facts,
        include_superseded=include_superseded,
        known_regions=ctx.known_regions,
    )


@mcp.tool(
    title="List episodes",
    description=(
        "List the source content units currently in the graph, newest first, "
        "optionally scoped to regions. Use this to audit what has actually been "
        "ingested for a region before concluding that a feature is undocumented."
    ),
)
async def list_episodes(
    group_ids: list[str] | None = None,
    limit: int = 10,
) -> ListEpisodesResponse:
    ctx = get_app_context()
    return await handlers.list_episodes(
        ctx.graphiti,
        group_ids=group_ids,
        limit=limit,
        known_regions=ctx.known_regions,
    )


@mcp.tool(
    title="Add episode",
    description=(
        "Ingest one unit of document content into the graph, extracting entities and "
        "relationships from it. Provenance is mandatory: region, lifecycle stage "
        "(GL/AGL), source document ID and filename must all be supplied, so no fact "
        "can enter the graph without an attributable source. This call is slow "
        "(it makes LLM calls) — expect several seconds."
    ),
)
async def add_episode(
    content: str,
    region: str,
    source_document_id: str,
    source_filename: str,
    lifecycle_stage: Literal["GL", "AGL"] | None = None,
    source_context: dict[str, str] | None = None,
    section_path: str = "",
    content_type: str = "paragraph",
    page_start: int | None = None,
    page_end: int | None = None,
    document_date: datetime | None = None,
) -> AddEpisodeResponse:
    ctx = get_app_context()

    if ctx.known_regions and region.upper() not in {r.upper() for r in ctx.known_regions}:
        return AddEpisodeResponse(
            error=make_error(
                ErrorCode.INVALID_ARGUMENT,
                f"Unknown region {region!r}. Known regions: {', '.join(ctx.known_regions)}.",
            )
        )

    try:
        provenance = Provenance(
            source_document_id=source_document_id,
            source_filename=source_filename,
            region=region,
            lifecycle_stage=lifecycle_stage,
            source_context=source_context,
            section_path=section_path,
            content_type=content_type,
            page_start=page_start,
            page_end=page_end,
            document_date=document_date,
            ingestion_timestamp=datetime.now(tz=None).astimezone(),
        )
    except ValueError as exc:
        return AddEpisodeResponse(
            error=make_error(ErrorCode.INVALID_ARGUMENT, "Invalid provenance", detail=str(exc))
        )

    return await handlers.add_episode(
        ctx.graphiti,
        content=content,
        provenance=provenance,
        reference_time=document_date,
    )


@mcp.tool(
    title="Delete episode",
    description=(
        "Retract one ingested episode by UUID. Entities and facts that other episodes "
        "also support are kept; only knowledge unique to this episode is removed."
    ),
)
async def delete_episode(uuid: str) -> DeleteEpisodeResponse:
    ctx = get_app_context()
    return await handlers.delete_episode(ctx.graphiti, uuid=uuid)


@mcp.tool(
    title="Graph status",
    description=(
        "Health probe: is the graph database reachable, which regions have content, "
        "and how many episodes are loaded. Makes no LLM calls, so it distinguishes a "
        "database outage from a model-provider outage."
    ),
)
async def graph_status() -> GraphStatusResponse:
    ctx = get_app_context()
    return await handlers.graph_status(ctx.graphiti, known_regions=ctx.known_regions)


@mcp.tool(
    title="Ingest document",
    description=(
        "Full document intake pipeline: submits a local file path (PDF, DOCX, XLSX, Markdown) "
        "for layout-aware parsing, structural segmentation, contextual blurb generation, "
        "and multi-region graph ingestion."
    ),
)
async def ingest_document(
    file_path: str,
    region: str | None = None,
    lifecycle_stage: str | None = None,
    source_context: dict[str, str] | None = None,
    force: bool = False,
    use_llm_blurbs: bool = True,
) -> IngestDocumentResponse:
    ctx = get_app_context()
    return await handlers.ingest_document(
        ctx.graphiti,
        file_path=file_path,
        region=region,
        lifecycle_stage=lifecycle_stage,
        source_context=source_context,
        force=force,
        use_llm_blurbs=use_llm_blurbs,
        known_regions=ctx.known_regions,
    )


@mcp.tool(
    title="Delete document",
    description=(
        "Retract an entire document and all its derived episodes from the graph. "
        "Shared entities and facts supported by other active documents are preserved."
    ),
)
async def delete_document(
    source_document_id: str | None = None,
    source_filename: str | None = None,
    region: str | None = None,
) -> DeleteDocumentResponse:
    ctx = get_app_context()
    return await handlers.delete_document(
        ctx.graphiti,
        source_document_id=source_document_id,
        source_filename=source_filename,
        region=region,
        known_regions=ctx.known_regions,
    )


@mcp.tool(
    title="Get ingestion status",
    description=(
        "Check processing and idempotency status for a document. Reports whether "
        "the file or document ID has already been ingested, its episode count, and regions."
    ),
)
async def get_ingestion_status(
    file_path: str | None = None,
    source_document_id: str | None = None,
) -> GetIngestionStatusResponse:
    ctx = get_app_context()
    return await handlers.get_ingestion_status(
        ctx.graphiti,
        file_path=file_path,
        source_document_id=source_document_id,
        known_regions=ctx.known_regions,
    )


@mcp.tool(
    title="Get entity subgraph",
    description=(
        "Extract an N-hop neighborhood subgraph around a central entity to analyze "
        "connected concepts, capabilities, or policies. Hop depth is bounded."
    ),
)
async def get_entity_subgraph(
    uuid: str,
    depth: int = 1,
    region: str | None = None,
    include_superseded: bool = False,
) -> GetEntitySubgraphResponse:
    ctx = get_app_context()
    return await handlers.get_entity_subgraph(
        ctx.graphiti,
        uuid=uuid,
        depth=depth,
        region=region,
        include_superseded=include_superseded,
        known_regions=ctx.known_regions,
    )


@mcp.tool(
    title="Multi-query search",
    description=(
        "Execute multi-faceted enterprise search via query variations and HyDE decomposition, "
        "fusing multi-signal search results with Reciprocal Rank Fusion."
    ),
)
async def multi_query_search(
    query: str,
    group_ids: list[str] | None = None,
    limit: int = 10,
    include_superseded: bool = False,
) -> MultiQuerySearchResponse:
    ctx = get_app_context()
    return await handlers.multi_query_search(
        ctx.graphiti,
        query=query,
        group_ids=group_ids,
        limit=limit,
        include_superseded=include_superseded,
        known_regions=ctx.known_regions,
    )


@mcp.tool(
    title="Compare documents",
    description=(
        "Compare facts, policies, or specifications extracted from Document A vs Document B. "
        "Identifies common entities, unique facts, and potential conflicting statements."
    ),
)
async def compare_documents(
    doc_a_id: str,
    doc_b_id: str,
    topic: str | None = None,
    group_ids: list[str] | None = None,
) -> CompareDocumentsResponse:
    ctx = get_app_context()
    return await handlers.compare_documents(
        ctx.graphiti,
        doc_a_id=doc_a_id,
        doc_b_id=doc_b_id,
        topic=topic,
        group_ids=group_ids,
        known_regions=ctx.known_regions,
    )


@mcp.tool(
    title="Explore topics",
    description=(
        "Surface high-level semantic topic clusters across the graph generated by "
        "Graphiti's Leiden community detection algorithm."
    ),
)
async def explore_topics(
    group_ids: list[str] | None = None,
    limit: int = 10,
) -> ExploreTopicsResponse:
    ctx = get_app_context()
    return await handlers.explore_topics(
        ctx.graphiti,
        group_ids=group_ids,
        limit=limit,
        known_regions=ctx.known_regions,
    )


@mcp.tool(
    title="Trace fact history",
    description=(
        "Audit the temporal evolution of relationships for an entity over time. "
        "Traces GL -> AGL supersession timeline and disputed facts across document revisions."
    ),
)
async def trace_fact_history(
    entity_uuid: str,
    relation_name: str | None = None,
    region: str | None = None,
) -> TraceFactHistoryResponse:
    ctx = get_app_context()
    return await handlers.trace_fact_history(
        ctx.graphiti,
        entity_uuid=entity_uuid,
        relation_name=relation_name,
        region=region,
        known_regions=ctx.known_regions,
    )



# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="knowledge-engine-mcp",
        description="MCP server exposing the multi-region knowledge graph.",
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default=os.environ.get("MCP_TRANSPORT", "stdio"),
        help="Transport to serve on (default: stdio, which is what MCP clients expect).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for HTTP transports.")
    parser.add_argument("--port", type=int, default=8000, help="Bind port for HTTP transports.")
    parser.add_argument(
        "--log-level",
        default=os.environ.get("LOG_LEVEL", "INFO"),
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args(argv)

    # stdout is the MCP wire on stdio transport — any stray print corrupts the
    # protocol stream. Send all logging to stderr.
    #
    # `force=True` is required, not tidiness. Importing the mcp SDK pulls in
    # rich, which installs its own root handler; a plain basicConfig() is a
    # no-op once a handler exists, so --log-level was silently ignored and the
    # server emitted rich-formatted INFO on every client connection.
    level = getattr(logging, args.log_level)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )
    logging.getLogger().setLevel(level)

    # Third-party loggers that are informative when debugging and pure noise
    # otherwise. graphiti_core logs one line per index on every startup, and
    # httpx logs a line per embedding request during a search.
    if level > logging.DEBUG:
        for noisy in ("graphiti_core", "httpx", "httpcore", "openai", "neo4j", "posthog"):
            logging.getLogger(noisy).setLevel(max(level, logging.WARNING))

    # Fail loudly and early on missing configuration, before the event loop
    # starts and errors get buried in transport noise.
    try:
        settings = ke_config.get_settings()
    except Exception as exc:  # noqa: BLE001
        print(f"Configuration error: {exc}", file=sys.stderr)
        print("Copy infra/.env.example to .env and fill it in.", file=sys.stderr)
        return 2

    if not settings.llm_api_key:
        print(
            "LLM_API_KEY is not set. Search and ingestion both require an LLM/embedding "
            "provider. Set it in .env before starting the server.",
            file=sys.stderr,
        )
        return 2

    if args.transport == "stdio":
        mcp.run("stdio")
    else:
        mcp.run(args.transport, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
