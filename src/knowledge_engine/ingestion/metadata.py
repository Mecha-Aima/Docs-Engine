"""
Metadata tagging -> Episode construction.

"As an engineer, I can turn segmented content into metadata-tagged episodes
ready for Graphiti" — every unit ingested carries region, lifecycle stage,
source doc, and timestamp, plus a contextual blurb.

This module takes the Segments produced by segmentation/chunker.py and
wraps each one into an Episode: the exact shape Graphiti expects to ingest.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional, Union

from pydantic import BaseModel, Field

from knowledge_engine.ingestion.segmentation.chunker import Segment


class GLAGLStage(str, Enum):
    """
    Ground Layer / Above-Ground Layer — the temporal/versioning concept
    used by graph/temporal.py to decide what supersedes what.
    """
    GL = "GL"    # baseline / ground-truth layer
    AGL = "AGL"  # above-ground layer — newer, provisional or superseding fact
    FINAL = "FINAL"
    DRAFT = "DRAFT"
    RELEASE = "RELEASE"


@dataclass
class MetadataTag:
    source_doc: str
    region: str = "GLOBAL"
    gl_agl_stage: Optional[Union[GLAGLStage, str]] = None
    source_context: Optional[dict[str, str]] = None
    timestamp: Optional[str] = None
    extra: Optional[dict[str, Any]] = None

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()
        if self.extra is None:
            self.extra = {}
        if self.source_context is not None:
            if not isinstance(self.source_context, dict):
                raise ValueError("source_context must be a dictionary")
            cleaned_ctx: dict[str, str] = {}
            for k, v in self.source_context.items():
                if not isinstance(k, str) or not k.strip():
                    raise ValueError("source_context keys must be non-empty strings")
                cleaned_ctx[k] = str(v)
            self.source_context = cleaned_ctx if cleaned_ctx else None

        if self.gl_agl_stage is not None:
            stage_str = (
                self.gl_agl_stage.value
                if isinstance(self.gl_agl_stage, Enum)
                else str(self.gl_agl_stage)
            ).strip()
            self.gl_agl_stage = stage_str
            if self.source_context is None:
                self.source_context = {}
            self.source_context["lifecycle_stage"] = stage_str
        elif self.source_context and "lifecycle_stage" in self.source_context:
            self.gl_agl_stage = self.source_context["lifecycle_stage"]

    def validate(self) -> None:
        if not self.region:
            self.region = "GLOBAL"
        if not self.source_doc:
            raise ValueError("MetadataTag.source_doc is required")
        if self.timestamp:
            datetime.fromisoformat(self.timestamp.replace("Z", "+00:00"))
        if self.gl_agl_stage is not None:
            stage_upper = str(self.gl_agl_stage).upper()
            allowed = {"GL", "AGL", "FINAL", "DRAFT", "RELEASE", "REVIEW", "SOP"}
            if stage_upper in allowed:
                self.gl_agl_stage = stage_upper
                if self.source_context and "lifecycle_stage" in self.source_context:
                    self.source_context["lifecycle_stage"] = stage_upper
            else:
                raise ValueError(
                    f"lifecycle_stage must be one of {sorted(list(allowed))}, got {self.gl_agl_stage!r}"
                )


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
        """
        attrs: dict[str, Any] = {
            "source_document_id": self.metadata.source_doc,
            "region": self.metadata.region or "GLOBAL",
            "segment_type": self.segment_type,
            **(self.metadata.extra or {}),
        }
        if self.metadata.gl_agl_stage is not None:
            stage = (
                self.metadata.gl_agl_stage.value
                if isinstance(self.metadata.gl_agl_stage, Enum)
                else str(self.metadata.gl_agl_stage)
            )
            attrs["lifecycle_stage"] = stage
        if self.metadata.source_context is not None:
            attrs["source_context"] = self.metadata.source_context

        return {
            "name": self.episode_id,
            "episode_body": f"{self.blurb}\n\n{self.content}".strip(),
            "source": self.metadata.source_doc,
            "group_id": self.metadata.region or "GLOBAL",
            "reference_time": self.metadata.timestamp,
            "attributes": attrs,
        }


def build_episode(
    segment: Segment,
    *,
    source_doc: str,
    blurb: str,
    region: str = "GLOBAL",
    gl_agl_stage: Optional[Union[GLAGLStage, str]] = None,
    source_context: Optional[dict[str, str]] = None,
    timestamp: Optional[str] = None,
    extra: Optional[dict[str, Any]] = None,
) -> Episode:
    """Wrap one Segment + its blurb into a metadata-tagged Episode."""
    tag = MetadataTag(
        region=region,
        gl_agl_stage=gl_agl_stage,
        source_context=source_context,
        source_doc=source_doc,
        timestamp=timestamp or datetime.now(timezone.utc).isoformat(),
        extra=extra or {},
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
    source_doc: str,
    blurbs_by_segment_id: dict,
    region: str = "GLOBAL",
    gl_agl_stage: Optional[Union[GLAGLStage, str]] = None,
    source_context: Optional[dict[str, str]] = None,
    extra: Optional[dict[str, Any]] = None,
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
                source_context=source_context,
                source_doc=source_doc,
                blurb=blurb,
                extra=extra,
            )
        )
    return episodes


class GraphitiMetadata(BaseModel):
    """
    Represents the metadata schema required for Graphiti add_episode() submission.
    """
    group_id: str = Field("GLOBAL", description="The region code identifying the Graphiti group_id.")
    lifecycle_stage: Optional[str] = Field(None, description="Lifecycle stage or version tag of the document.")
    source_context: Optional[dict[str, str]] = Field(None, description="Extensible source metadata tags.")
    source_path: str = Field(..., description="Path or identifier of the source document.")
    file_hash: str = Field(..., description="SHA-256 integrity hash of the document.")
    timestamp: str = Field(..., description="ISO 8601 timestamp of document intake.")
    extra: dict[str, Any] = Field(default_factory=dict, description="Additional enterprise metadata tags.")

    def to_graphiti_metadata(self) -> Dict[str, Any]:
        """
        Exports the schema as a plain dictionary for add_episode() metadata payload.
        """
        data: Dict[str, Any] = {
            "group_id": self.group_id,
            "source_path": self.source_path,
            "file_hash": self.file_hash,
            "timestamp": self.timestamp,
            **self.extra,
        }
        if self.lifecycle_stage is not None:
            data["lifecycle_stage"] = self.lifecycle_stage
        if self.source_context is not None:
            data["source_context"] = self.source_context
        return data