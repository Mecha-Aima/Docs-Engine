from typing import Dict, Any, Literal
from pydantic import BaseModel, Field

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
