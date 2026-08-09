"""
Metadata tagging -> Episode construction.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, Dict, Any, Literal
from pydantic import BaseModel, Field

from knowledge_engine.ingestion.segmentation.chunker import Segment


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


@dataclass
class Episode:
    """The final, Graphiti-ready ingestion unit."""
    episode_id: str
    segment_id: str
    segment_type: str
    content: str            
    blurb: str               
    metadata: GraphitiMetadata
    page_location: Optional[int]
    caption_ids: list        
    footnote_refs: list      

    def to_graphiti_payload(self) -> dict:
        """Shape this into whatever `add_episode()` on Graphiti's client expects."""
        payload_props = self.metadata.to_graphiti_metadata()
        payload_props["page_location"] = self.page_location
        
        return {
            "name": self.episode_id,
            "episode_body": f"{self.blurb}\n\n{self.content}",
            "source": self.metadata.source_path,
            "group_id": self.metadata.group_id,
            "reference_time": self.metadata.timestamp,
            **payload_props
        }


def build_episode(
    segment: Segment,
    *,
    metadata: GraphitiMetadata,
    blurb: str,
) -> Episode:
    """Wrap one Segment + its blurb into a metadata-tagged Episode."""
    return Episode(
        episode_id=f"{segment.segment_id}-ep",
        segment_id=segment.segment_id,
        segment_type=segment.segment_type.value,
        content=segment.text,
        blurb=blurb,
        metadata=metadata,
        page_location=segment.page_no,
        caption_ids=list(segment.caption_ids),
        footnote_refs=list(segment.footnote_refs),
    )


def build_episodes(
    segments: list[Segment],
    *,
    metadata: GraphitiMetadata,
    blurbs_by_segment_id: dict,
) -> list[Episode]:
    """Batch version converting multiple segments simultaneously."""
    return [
        build_episode(seg, metadata=metadata, blurb=blurbs_by_segment_id.get(seg.segment_id, ""))
        for seg in segments
    ]
