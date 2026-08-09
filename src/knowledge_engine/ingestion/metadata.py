"""
Metadata tagging -> Episode construction.

"As an engineer, I can turn segmented content into metadata-tagged episodes
ready for Graphiti" — every unit ingested carries region, GL/AGL stage,
source doc, and timestamp, plus a contextual blurb.

This module takes the Segments produced by segmentation/chunker.py and
wraps each one into an Episode: the exact shape Graphiti expects to ingest.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Optional, Dict, Any, Literal

from pydantic import BaseModel, Field

from knowledge_engine.ingestion.segmentation.chunker import Segment


class GLAGLStage(str, Enum):
    """
    Ground Layer / Above-Ground Layer — the temporal/versioning concept
    used by graph/temporal.py to decide what supersedes what. Confirm the
    exact allowed values with whoever owns DOC-20 (temporal.py) before
    treating this list as final — this is a reasonable starting guess.
    """
    GL = "GL"    # baseline / ground-truth layer
    AGL = "AGL"  # above-ground layer — newer, provisional or superseding fact


@dataclass
class MetadataTag:
    region: str                    # which regional graph this belongs to, e.g. "APAC", "EU"
    gl_agl_stage: GLAGLStage
    source_doc: str                # source document id / filename
    timestamp: str                 # ISO-8601 string; when this content was ingested
    extra: dict = None             # optional bag for anything project-specific

    def validate(self) -> None:
        if not self.region:
            raise ValueError("MetadataTag.region is required")
        if not self.source_doc:
            raise ValueError("MetadataTag.source_doc is required")
        # will raise if timestamp isn't a real ISO-8601 string
        datetime.fromisoformat(self.timestamp.replace("Z", "+00:00"))


@dataclass
class Episode:
    """The final, Graphiti-ready ingestion unit."""

    episode_id: str
    segment_id: str
    segment_type: str
    content: str            # the raw segment text/table-markdown/figure caption
    blurb: str               # contextual 1-2 sentence summary — see blurbs/
    metadata: MetadataTag
    caption_ids: list        # ids of caption episodes attached to this one, if any
    footnote_refs: list      # ids of footnote episodes this one cites, if any

    def to_graphiti_payload(self) -> dict:
        """
        Shape this into whatever `add_episode()` on Graphiti's client expects.
        Graphiti typically wants something like:
            { "name": ..., "episode_body": ..., "source": ..., "group_id": ...,
              "reference_time": ... }
        group_id is commonly used by Graphiti for multi-tenant / region
        partitioning — map metadata.region -> group_id here, confirm against
        graph/schema/ once that's settled by the Epic 2 team.
        """
        return {
            "name": self.episode_id,
            "episode_body": f"{self.blurb}\n\n{self.content}",
            "source": self.metadata.source_doc,
            "group_id": self.metadata.region,
            "reference_time": self.metadata.timestamp,
        }


def build_episode(
    segment: Segment,
    *,
    region: str,
    gl_agl_stage: GLAGLStage,
    source_doc: str,
    blurb: str,
    timestamp: Optional[str] = None,
) -> Episode:
    """Wrap one Segment + its blurb into a metadata-tagged Episode."""
    tag = MetadataTag(
        region=region,
        gl_agl_stage=gl_agl_stage,
        source_doc=source_doc,
        timestamp=timestamp or datetime.now(timezone.utc).isoformat(),
    )
    tag.validate()

    return Episode(
        episode_id=f"{segment.segment_id}-ep",
        segment_id=segment.segment_id,
        segment_type=segment.segment_type.value,
        content=segment.text,
        blurb=blurb,
        metadata=tag,
        caption_ids=list(segment.caption_ids),
        footnote_refs=list(segment.footnote_refs),
    )


def build_episodes(
    segments: list[Segment],
    *,
    region: str,
    gl_agl_stage: GLAGLStage,
    source_doc: str,
    blurbs_by_segment_id: dict,
) -> list[Episode]:
    """Batch version — one blurb per segment_id, produced by blurbs/blurb_generator.py."""
    episodes = []
    for seg in segments:
        blurb = blurbs_by_segment_id.get(seg.segment_id, "")
        episodes.append(
            build_episode(
                seg,
                region=region,
                gl_agl_stage=gl_agl_stage,
                source_doc=source_doc,
                blurb=blurb,
            )
        )
    return episodes


class GraphitiMetadata(BaseModel):
    """
    Represents the metadata schema required for Graphiti add_episode() submission.
    """
    group_id: str = Field(..., description="The region code identifying the Graphiti group_id.")
    lifecycle_stage: Literal["GL", "AGL"] = Field(..., description="Lifecycle stage of the document.")
    source_path: str = Field(..., description="Path or identifier of the source document.")
    file_hash: str = Field(..., description="SHA-256 integrity hash of the document.")
    timestamp: str = Field(..., description="ISO 8601 timestamp of document intake.")

    def to_graphiti_metadata(self) -> Dict[str, Any]:
        """
        Exports the schema as a plain dictionary for add_episode() metadata payload.
        """
        return {
            "group_id": self.group_id,
            "lifecycle_stage": self.lifecycle_stage,
            "source_path": self.source_path,
            "file_hash": self.file_hash,
            "timestamp": self.timestamp,
        }