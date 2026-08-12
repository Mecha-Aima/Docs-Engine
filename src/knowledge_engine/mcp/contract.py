"""
mcp/contract.py  —  DOC-29
============================
The MCP server's tool contract, as executable Pydantic models.

This module is the single source of truth for what every tool accepts and
returns. `docs/mcp-tool-contract.md` is the prose companion; if the two ever
disagree, this file wins — the MCP SDK generates each tool's JSON Schema
directly from these annotations, so this is what clients actually see.

Design rules
------------
1. **Every fact-bearing result carries provenance.** There is no result
   model in this file that returns a fact without a `provenance` field.
   The whole point of the system (implementation plan §2, §4) is that a
   returned fact can be traced to a region, a document, and a date. A tool
   that returns bare text would quietly undo that.

2. **Errors are returned, not raised.** Every tool returns a model with an
   `error: ToolError | None` field rather than throwing. An MCP client that
   receives a protocol-level exception gets an opaque string and typically
   gives up; a client that receives `{"error": {"code": "BACKEND_UNAVAILABLE",
   ...}}` can tell the user something useful, or retry. Unexpected
   exceptions are caught at the handler boundary and mapped onto this
   taxonomy (see `handlers.py`).

3. **Empty is not an error.** A search that matches nothing returns
   `results=[]` with `error=None`. "This feature is not documented in your
   region" is a real, useful answer — collapsing it into an error would
   make the cross-region case indistinguishable from a broken backend.

4. **`group_ids` is always plural and always optional.** Omitted means "all
   regions". This makes region-scoped and cross-region queries the same
   call with a different argument (implementation plan §5.3), instead of
   two divergent code paths.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from knowledge_engine.mcp.provenance import Provenance

# ---------------------------------------------------------------------------
# Error taxonomy
# ---------------------------------------------------------------------------


class ErrorCode(StrEnum):
    """
    Closed set of machine-readable failure modes.

    Kept deliberately small. Each code answers a different question for the
    calling agent: "should I retry?", "should I fix my arguments?", or
    "should I tell the user this is broken?".
    """

    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    """Caller's fault, deterministic. Retrying unchanged will fail again.
    e.g. limit=0, an unknown region code, a malformed UUID."""

    NOT_FOUND = "NOT_FOUND"
    """A directly-addressed object does not exist. Only used for lookups by
    identity (uuid); never for a search that matched nothing."""

    BACKEND_UNAVAILABLE = "BACKEND_UNAVAILABLE"
    """The graph database could not be reached. Transient — retry is sensible."""

    UPSTREAM_MODEL_ERROR = "UPSTREAM_MODEL_ERROR"
    """The LLM or embedding provider failed: auth, rate limit, timeout, or
    malformed structured output. Distinguished from BACKEND_UNAVAILABLE
    because the fix is completely different (credentials/quota, not the DB)."""

    INTERNAL_ERROR = "INTERNAL_ERROR"
    """Anything unclassified. Always logged server-side with a traceback;
    the client gets a message, never a stack trace."""


class ToolError(BaseModel):
    """Structured error returned inside a successful MCP tool response."""

    code: ErrorCode
    message: str = Field(description="Human-readable, safe to show a user. Never a stack trace.")
    retryable: bool = Field(
        default=False,
        description="True when re-issuing the identical call could plausibly succeed.",
    )
    detail: str | None = Field(
        default=None,
        description="Optional extra context, e.g. which argument was rejected.",
    )


RETRYABLE_CODES = frozenset({ErrorCode.BACKEND_UNAVAILABLE, ErrorCode.UPSTREAM_MODEL_ERROR})


def make_error(code: ErrorCode, message: str, detail: str | None = None) -> ToolError:
    """Build a ToolError with `retryable` derived from the code."""
    return ToolError(code=code, message=message, retryable=code in RETRYABLE_CODES, detail=detail)


# ---------------------------------------------------------------------------
# Provenance envelope
# ---------------------------------------------------------------------------


class ProvenanceEnvelope(BaseModel):
    """
    Provenance as returned to a client, including the degraded case.

    `available=False` means the source episode existed but its
    `source_description` was not written by this system's ingestion pipeline
    (see `provenance.py`). The raw string is passed through so a human can
    still make sense of it, and the flag makes the gap visible instead of
    silently returning nulls.
    """

    available: bool
    episode_uuid: str | None = Field(
        default=None, description="Episode this fact was extracted from"
    )
    region: str | None = Field(default=None, description="Region code — the episode's group_id")
    citation: str | None = Field(
        default=None, description="One-line human-readable source citation"
    )
    record: Provenance | None = Field(
        default=None, description="Full structured provenance when available"
    )
    raw_source_description: str | None = Field(
        default=None,
        description="Unparsed source_description; populated when available=False",
    )


# ---------------------------------------------------------------------------
# Result payloads
# ---------------------------------------------------------------------------


class TemporalState(BaseModel):
    """
    A fact's validity window — the mechanism that carries GL -> AGL
    supersession (implementation plan §3.2, §5.4).
    """

    valid_at: datetime | None = Field(default=None, description="When the fact became true")
    invalid_at: datetime | None = Field(
        default=None, description="When the fact stopped being true; set on supersession"
    )
    expired_at: datetime | None = Field(
        default=None, description="When Graphiti marked the edge as no longer current"
    )
    is_current: bool = Field(description="True when neither invalid_at nor expired_at is set")


class FactResult(BaseModel):
    """A single relationship (Graphiti EntityEdge) with full provenance."""

    uuid: str
    fact: str = Field(description="Natural-language statement of the relationship")
    relation_name: str = Field(description="Edge type, e.g. IMPLEMENTS, SUPERSEDES")
    source_node_uuid: str
    target_node_uuid: str
    group_id: str = Field(description="Region this fact was recorded in")
    temporal: TemporalState
    attributes: dict[str, Any] = Field(default_factory=dict)
    provenance: list[ProvenanceEnvelope] = Field(
        default_factory=list,
        description=(
            "One entry per episode that produced this fact. More than one means "
            "the same fact was corroborated by multiple documents — possibly from "
            "different regions."
        ),
    )


class EntityResult(BaseModel):
    """A single entity (Graphiti EntityNode) with full provenance."""

    uuid: str
    name: str
    summary: str = ""
    labels: list[str] = Field(
        default_factory=list, description="Entity types, e.g. ['Entity', 'Capability']"
    )
    group_id: str = Field(description="Region this entity was recorded in")
    attributes: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None
    provenance: list[ProvenanceEnvelope] = Field(default_factory=list)


class EpisodeResult(BaseModel):
    """A single ingested unit of source content."""

    uuid: str
    name: str
    group_id: str
    source: str = Field(description="EpisodeType value: text | message | json")
    content: str
    valid_at: datetime | None = None
    created_at: datetime | None = None
    entity_edge_uuids: list[str] = Field(default_factory=list)
    provenance: ProvenanceEnvelope


# ---------------------------------------------------------------------------
# Tool responses
# ---------------------------------------------------------------------------


class _BaseResponse(BaseModel):
    error: ToolError | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class SearchFactsResponse(_BaseResponse):
    """Response of `search_facts`."""

    query: str = ""
    searched_group_ids: list[str] | None = Field(
        default=None, description="None means all regions were searched"
    )
    results: list[FactResult] = Field(default_factory=list)


class SearchEntitiesResponse(_BaseResponse):
    """Response of `search_entities`."""

    query: str = ""
    searched_group_ids: list[str] | None = None
    results: list[EntityResult] = Field(default_factory=list)


class GetEntityResponse(_BaseResponse):
    """Response of `get_entity`."""

    entity: EntityResult | None = None
    facts: list[FactResult] = Field(
        default_factory=list,
        description="Relationships attached to this entity, newest first",
    )


class ListEpisodesResponse(_BaseResponse):
    """Response of `list_episodes`."""

    group_ids: list[str] | None = None
    results: list[EpisodeResult] = Field(default_factory=list)


class AddEpisodeResponse(_BaseResponse):
    """Response of `add_episode`."""

    episode_uuid: str | None = None
    entities_created: int = 0
    facts_created: int = 0
    entity_names: list[str] = Field(default_factory=list)


class DeleteEpisodeResponse(_BaseResponse):
    """Response of `delete_episode`."""

    episode_uuid: str | None = None
    deleted: bool = False


class GraphStatusResponse(_BaseResponse):
    """Response of `graph_status` — a cheap health/observability probe."""

    backend: str = ""
    connected: bool = False
    group_ids: list[str] = Field(
        default_factory=list, description="Regions currently present in the graph"
    )
    episode_count: int = 0
    indices_ready: bool = False


# ---------------------------------------------------------------------------
# Enterprise RAG Extension Tool Responses
# ---------------------------------------------------------------------------


class IngestDocumentResponse(_BaseResponse):
    """Response of `ingest_document`."""

    source_document_id: str = ""
    file_path: str = ""
    episodes_created: int = 0
    extractable_episodes: int = 0
    skipped_episodes: int = 0
    region: str = ""
    lifecycle_stage: str | None = None
    source_context: dict[str, str] | None = None
    already_ingested: bool = False


class DeleteDocumentResponse(_BaseResponse):
    """Response of `delete_document`."""

    source_document_id: str = ""
    episodes_deleted: int = 0
    deleted: bool = False


class GetIngestionStatusResponse(_BaseResponse):
    """Response of `get_ingestion_status`."""

    file_path: str | None = None
    source_document_id: str | None = None
    file_hash: str | None = None
    ingested: bool = False
    episode_count: int = 0
    regions: list[str] = Field(default_factory=list)
    ingestion_timestamps: list[datetime] = Field(default_factory=list)


class GetEntitySubgraphResponse(_BaseResponse):
    """Response of `get_entity_subgraph`."""

    center_entity_uuid: str = ""
    center_entity: EntityResult | None = None
    depth: int = 1
    connected_entities: list[EntityResult] = Field(default_factory=list)
    edges: list[FactResult] = Field(default_factory=list)


class MultiQuerySearchResponse(_BaseResponse):
    """Response of `multi_query_search`."""

    original_query: str = ""
    expanded_queries: list[str] = Field(default_factory=list)
    searched_group_ids: list[str] | None = None
    results: list[FactResult] = Field(default_factory=list)


class CompareDocumentsResponse(_BaseResponse):
    """Response of `compare_documents`."""

    doc_a_id: str = ""
    doc_b_id: str = ""
    topic: str | None = None
    doc_a_facts: list[FactResult] = Field(default_factory=list)
    doc_b_facts: list[FactResult] = Field(default_factory=list)
    common_entities: list[EntityResult] = Field(default_factory=list)
    conflicting_facts: list[dict[str, Any]] = Field(default_factory=list)
    diff_summary: str | None = None


class CommunityCluster(BaseModel):
    """A semantic community cluster generated by Graphiti's Leiden algorithm."""

    community_id: str = ""
    name: str = ""
    summary: str = ""
    entity_count: int = 0
    group_id: str | None = None


class ExploreTopicsResponse(_BaseResponse):
    """Response of `explore_topics`."""

    group_ids: list[str] | None = None
    communities: list[CommunityCluster] = Field(default_factory=list)


class FactHistoryEntry(BaseModel):
    """A single historical state of a relationship/fact in the graph."""

    fact_uuid: str = ""
    fact: str = ""
    relation_name: str = ""
    temporal: TemporalState
    provenance: list[ProvenanceEnvelope] = Field(default_factory=list)
    disputed: bool = False


class TraceFactHistoryResponse(_BaseResponse):
    """Response of `trace_fact_history`."""

    entity_uuid: str = ""
    entity_name: str = ""
    relation_name: str | None = None
    history: list[FactHistoryEntry] = Field(default_factory=list)

