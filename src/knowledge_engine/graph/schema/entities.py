"""Custom Graphiti entity types for the enterprise documentation graph."""

from datetime import datetime

from pydantic import BaseModel, Field


class Organization(BaseModel):
    """A company, subsidiary, department, team, business unit, or external organization."""

    description: str | None = Field(None, description="What the organization is or does.")
    subtype: str | None = Field(
        None,
        description="Generic category such as company, department, business_unit, team, vendor, or regulator.",
    )
    region: str | None = Field(None, description="Region or business area when explicitly stated.")


class Product(BaseModel):
    """A product, platform, service, system, module, or component described by documents."""

    description: str | None = Field(None, description="What the product, platform, or system does.")
    subtype: str | None = Field(
        None,
        description="Domain-neutral category such as platform, service, hardware, module, or component.",
    )
    version: str | None = Field(None, description="Version, release, model, or edition if present.")
    status: str | None = Field(None, description="Current product status if stated.")


class Capability(BaseModel):
    """A functional capability, feature, behavior, or user-facing ability of a product or process."""

    description: str | None = Field(None, description="What the capability enables or performs.")
    subtype: str | None = Field(
        None,
        description="Domain-specific sub-classification, e.g. safety_feature, financial_module, workflow_feature.",
    )
    status: str | None = Field(None, description="Availability or maturity status if stated.")


class Process(BaseModel):
    """A workflow, procedure, operational process, or repeatable business activity."""

    description: str | None = Field(None, description="What the process is intended to accomplish.")
    subtype: str | None = Field(
        None, description="Category such as approval, escalation, maintenance, QA, or onboarding."
    )
    owner: str | None = Field(
        None, description="Responsible team, role, or organization when present."
    )
    status: str | None = Field(
        None, description="Draft, active, deprecated, or other stated process status."
    )


class Requirement(BaseModel):
    """A rule, specification, constraint, acceptance criterion, or mandatory condition."""

    description: str | None = Field(
        None, description="The requirement or constraint in natural language."
    )
    subtype: str | None = Field(
        None,
        description="Category such as technical, regulatory, security, operational, or quality.",
    )
    priority: str | None = Field(
        None, description="Priority, severity, or mandatory level if stated."
    )
    effective_date: datetime | None = Field(
        None, description="Date the requirement takes effect if stated."
    )


class Policy(BaseModel):
    """An internal policy, external standard, regulation, or governance rule."""

    description: str | None = Field(None, description="What the policy governs.")
    subtype: str | None = Field(
        None,
        description="Policy category such as compliance, security, HR, support, or regulatory.",
    )
    authority: str | None = Field(
        None, description="Issuing authority or owning organization if stated."
    )
    effective_date: datetime | None = Field(
        None, description="Date the policy becomes effective if stated."
    )


class Document(BaseModel):
    """A source document such as a spec, release note, report, handbook page, manual, spreadsheet, or SOP."""

    description: str | None = Field(
        None, description="Short description of the document's purpose or contents."
    )
    subtype: str | None = Field(
        None,
        description="Document category such as spec, release_note, manual, report, SOP, or policy.",
    )
    source_document_id: str | None = Field(
        None, description="Stable source document identifier from ingestion metadata."
    )
    source_filename: str | None = Field(None, description="Original filename or source title.")
    lifecycle_stage: str | None = Field(
        None, description="Lifecycle stage such as GL, AGL, draft, final, release, or hotfix."
    )
    region: str | None = Field(
        None, description="Origin region or partition for the source document."
    )
    version: str | None = Field(None, description="Document version or revision if stated.")
    published_at: datetime | None = Field(
        None, description="Publication or document reference date if stated."
    )


class Event(BaseModel):
    """A dated occurrence, milestone, release, approval, launch, update, or operational event."""

    description: str | None = Field(None, description="What happened.")
    subtype: str | None = Field(
        None,
        description="Category such as release, go_live, update, approval, incident, or review.",
    )
    lifecycle_stage: str | None = Field(
        None, description="Lifecycle stage associated with the event if present."
    )
    region: str | None = Field(
        None, description="Region or partition associated with the event if stated."
    )
    occurred_at: datetime | None = Field(None, description="When the event occurred if stated.")


ENTITY_TYPE_CLASSES: dict[str, type[BaseModel]] = {
    "Organization": Organization,
    "Product": Product,
    "Capability": Capability,
    "Process": Process,
    "Requirement": Requirement,
    "Policy": Policy,
    "Document": Document,
    "Event": Event,
}
