"""Custom Graphiti edge types for the enterprise documentation graph."""

from datetime import datetime

from pydantic import BaseModel, Field


class PartOf(BaseModel):
    """A structural containment relationship where one entity belongs to or is included in another."""

    evidence: str | None = Field(
        None, description="Textual evidence for the containment relationship."
    )
    source_document_id: str | None = Field(
        None, description="Source document identifier supporting the relationship."
    )
    confidence: float | None = Field(
        None, description="Confidence in the extracted relationship when available."
    )


class Implements(BaseModel):
    """A product, process, system, or organization implements a capability or requirement."""

    evidence: str | None = Field(
        None, description="Textual evidence for the implementation relationship."
    )
    status: str | None = Field(None, description="Implementation status if stated.")
    source_document_id: str | None = Field(
        None, description="Source document identifier supporting the relationship."
    )
    confidence: float | None = Field(
        None, description="Confidence in the extracted relationship when available."
    )


class DependsOn(BaseModel):
    """One entity requires, relies on, or is blocked by another entity."""

    reason: str | None = Field(None, description="Reason for the dependency if stated.")
    evidence: str | None = Field(None, description="Textual evidence for the dependency.")
    source_document_id: str | None = Field(
        None, description="Source document identifier supporting the relationship."
    )
    confidence: float | None = Field(
        None, description="Confidence in the extracted relationship when available."
    )


class GovernedBy(BaseModel):
    """A product, capability, process, document, or organization is controlled by a policy or requirement."""

    reason: str | None = Field(None, description="Why the governing rule applies if stated.")
    evidence: str | None = Field(
        None, description="Textual evidence for the governance relationship."
    )
    source_document_id: str | None = Field(
        None, description="Source document identifier supporting the relationship."
    )
    confidence: float | None = Field(
        None, description="Confidence in the extracted relationship when available."
    )


class OwnedBy(BaseModel):
    """A team, organization, role, or person is responsible for an entity."""

    responsibility: str | None = Field(None, description="Nature of ownership or responsibility.")
    evidence: str | None = Field(None, description="Textual evidence for ownership.")
    source_document_id: str | None = Field(
        None, description="Source document identifier supporting the relationship."
    )
    confidence: float | None = Field(
        None, description="Confidence in the extracted relationship when available."
    )


class Supersedes(BaseModel):
    """A document, event, requirement, policy, or fact replaces or updates an earlier one."""

    reason: str | None = Field(None, description="Reason the newer item supersedes the older item.")
    disputed: bool | None = Field(
        None, description="True when the superseded fact remains visible as disputed."
    )
    effective_at: datetime | None = Field(
        None, description="When the supersession becomes effective if stated."
    )
    evidence: str | None = Field(None, description="Textual evidence for the supersession.")
    source_document_id: str | None = Field(
        None, description="Source document identifier supporting the relationship."
    )
    confidence: float | None = Field(
        None, description="Confidence in the extracted relationship when available."
    )


class MentionedIn(BaseModel):
    """An entity is referenced by a source document or document section."""

    section_path: str | None = Field(
        None, description="Document section where the entity is mentioned."
    )
    page_range: str | None = Field(None, description="Page range where the mention appears.")
    evidence: str | None = Field(None, description="Snippet supporting the mention.")
    source_document_id: str | None = Field(
        None, description="Source document identifier supporting the relationship."
    )
    confidence: float | None = Field(
        None, description="Confidence in the extracted relationship when available."
    )


class RelatedTo(BaseModel):
    """A deliberate catch-all relationship for real but not yet classified connections."""

    reason: str | None = Field(None, description="Why these entities are related.")
    evidence: str | None = Field(None, description="Textual evidence for the relationship.")
    source_document_id: str | None = Field(
        None, description="Source document identifier supporting the relationship."
    )
    confidence: float | None = Field(
        None, description="Confidence in the extracted relationship when available."
    )


EDGE_TYPE_CLASSES: dict[str, type[BaseModel]] = {
    "PartOf": PartOf,
    "Implements": Implements,
    "DependsOn": DependsOn,
    "GovernedBy": GovernedBy,
    "OwnedBy": OwnedBy,
    "Supersedes": Supersedes,
    "MentionedIn": MentionedIn,
    "RelatedTo": RelatedTo,
}
