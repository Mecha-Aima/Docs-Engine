"""
mcp/provenance.py  —  DOC-30 / DOC-34
=======================================
The provenance codec: how a segment's metadata gets *into* Graphiti at
ingestion time, and how the MCP query handlers get it back *out* at query
time so every returned fact can say "this came from document X, region Y,
lifecycle stage Z, dated W".

Why this module exists (a real graphiti-core 0.29.3 constraint)
----------------------------------------------------------------
`EpisodicNode` declares an `episode_metadata: dict[str, Any] | None` field
that looks like the obvious place to hang provenance. It is not usable:

    $ grep -rn "episode_metadata" graphiti_core/
    graphiti_core/nodes.py:329:    episode_metadata: dict[str, Any] | None = Field(

It is declared and never referenced again. `EpisodicNode.save()` builds an
explicit `episode_args` dict that omits it, and every backend's
`get_episode_node_save_query()` writes a fixed property set that omits it
too. Anything written there is dropped on save and always reads back None.
`Graphiti.add_episode()` does not even accept the argument.

The persisted, round-trippable properties on an Episodic node are exactly:
    uuid, name, group_id, source, source_description, content,
    entity_edges, created_at, valid_at

So the provenance carrier is **`source_description`**, holding a compact
JSON object. That is a reasonable fit — the field's own docstring is
"description of the data source" — and it survives save/load on FalkorDB,
Neo4j, Kuzu, and Neptune alike.

The rest of the metadata maps onto native fields:
    region          -> episode `group_id`      (implementation plan §5.3)
    document date   -> episode `valid_at`      (drives temporal supersession)
    segment label   -> episode `name`

The ingestion/write-side contract (for DOC-10 / DOC-11)
--------------------------------------------------------
`ingestion/pipeline.py` must call:

    await graphiti.add_episode(
        name=provenance.episode_name(),
        episode_body=blurbed_text,
        source_description=encode_provenance(provenance),   # <- this module
        reference_time=document_date,
        group_id=provenance.region,
        source=EpisodeType.text,
        entity_types=ENTITY_TYPES,
        edge_types=EDGE_TYPES,
    )

If ingestion writes `source_description` in any other shape, the MCP layer
degrades gracefully (see `decode_provenance`) but returns
`provenance_available=False`, and the answer to "where did this come from?"
is reduced to a raw string. That is the single highest-value invariant in
the whole system (implementation plan §4), so the handlers surface the
degradation explicitly rather than hiding it.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

# Bump when the on-disk shape changes incompatibly. Readers accept any
# version they recognise and fall back to raw text for anything they don't.
PROVENANCE_SCHEMA_VERSION = 1

# Discriminator key. Its presence is what distinguishes an encoded
# provenance record from a human-written source description.
PROVENANCE_MARKER = "ke_provenance"

VALID_LIFECYCLE_STAGES = ("GL", "AGL", "DRAFT", "FINAL", "RELEASE", "REVIEW", "SOP")


class Provenance(BaseModel):
    """
    Where a piece of knowledge came from.

    Mirrors `ingestion.metadata.MetadataTag` (DOC-10). It is deliberately a
    separate model rather than an import: this is the *wire* shape that
    crosses the graph boundary and is returned to MCP clients, and it must
    stay stable even if the ingestion-side dataclass grows internal fields.
    """

    source_document_id: str = Field(description="Stable, deterministic ID for the source file")
    source_filename: str = Field(description="Original human-readable filename")
    region: str = Field(description="Region code; also the episode's group_id")
    lifecycle_stage: str | None = Field(
        default=None, description="GL or AGL if applicable, else None"
    )
    source_context: dict[str, str] | None = Field(
        default=None, description="Extensible source metadata tags"
    )
    section_path: str = Field(default="", description="e.g. 'Chapter 3 > Section 4.2'")
    page_start: int | None = Field(default=None)
    page_end: int | None = Field(default=None)
    content_type: str = Field(default="paragraph", description="paragraph|table|figure|heading")
    document_date: datetime | None = Field(
        default=None,
        description="Date the source document is effective from. Mirrors the episode's valid_at.",
    )
    ingestion_timestamp: datetime | None = Field(default=None)

    @field_validator("lifecycle_stage")
    @classmethod
    def _check_lifecycle(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalised = str(value).strip().upper()
        if normalised not in VALID_LIFECYCLE_STAGES:
            raise ValueError(
                f"lifecycle_stage must be one of {VALID_LIFECYCLE_STAGES}, got {value!r}"
            )
        return normalised

    def episode_name(self) -> str:
        """A short, human-scannable episode name for the graph browser."""
        location = self.section_path or self.content_type
        tag = f"{self.region}/{self.lifecycle_stage}" if self.lifecycle_stage else self.region
        return f"{self.source_filename} [{tag}] {location}".strip()

    def citation(self) -> str:
        """One-line human-readable citation for an agent to quote."""
        tag = f"{self.region}/{self.lifecycle_stage}" if self.lifecycle_stage else self.region
        parts = [self.source_filename, tag]
        if self.section_path:
            parts.append(self.section_path)
        if self.page_start is not None:
            pages = (
                f"p.{self.page_start}"
                if self.page_end in (None, self.page_start)
                else f"pp.{self.page_start}-{self.page_end}"
            )
            parts.append(pages)
        if self.document_date is not None:
            parts.append(self.document_date.date().isoformat())
        return " | ".join(parts)


def encode_provenance(provenance: Provenance) -> str:
    """
    Serialise a Provenance into the string stored in `source_description`.

    Called by the ingestion pipeline (DOC-11) and by the Phase 0 spike.
    """
    payload: dict[str, Any] = {PROVENANCE_MARKER: PROVENANCE_SCHEMA_VERSION}
    payload.update(json.loads(provenance.model_dump_json(exclude_none=True)))
    # separators=(",", ":") keeps the stored string small; these are written
    # once per episode and read on every search hit.
    return json.dumps(payload, separators=(",", ":"))


def decode_provenance(source_description: str | None) -> Provenance | None:
    """
    Parse a `source_description` back into a Provenance.

    Returns None — never raises — when the string was not written by
    `encode_provenance`, when it is malformed, or when it comes from a
    schema version this build does not understand. Callers surface that as
    `provenance_available=False` plus the raw string, so a partially-migrated
    graph degrades to "we can show you the source text but not structured
    fields" rather than failing the whole query.
    """
    if not source_description:
        return None

    try:
        payload = json.loads(source_description)
    except (ValueError, TypeError):
        return None

    if not isinstance(payload, dict):
        return None

    version = payload.get(PROVENANCE_MARKER)
    if version != PROVENANCE_SCHEMA_VERSION:
        return None

    try:
        return Provenance.model_validate(
            {key: value for key, value in payload.items() if key != PROVENANCE_MARKER}
        )
    except ValueError:
        return None
