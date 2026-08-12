"""
Phase 0 spike — candidate entity/edge schema  (DOC-33)
========================================================
The eight entity types and eight edge types from implementation plan §5.1,
expressed as graphiti-core custom types so the spike can answer Phase 0
question (a): *do custom entity/edge types behave as documented?*

Why these live here and not in src/knowledge_engine/graph/schema/
------------------------------------------------------------------
That package is DOC-17 / DOC-18, owned by the Graph track on its own
branch. Defining them there from this branch would guarantee a merge
conflict on files this ticket does not own. The spike README is explicit
that this folder is scratch and must not be imported by src/.

So: these are the *candidate* definitions. Whatever the spike shows about
them (see spike_results.md) is the handover to DOC-17/DOC-18, who own the
production versions.

How graphiti-core 0.29.3 actually consumes these
-------------------------------------------------
Verified against the installed source rather than assumed:

  add_episode(
      entity_types = dict[str, type[BaseModel]],   # name -> Pydantic model
      edge_types   = dict[str, type[BaseModel]],   # name -> Pydantic model
      edge_type_map= dict[tuple[str, str], list[str]],
  )

- Entity/edge types are plain `pydantic.BaseModel` subclasses. They do NOT
  subclass Graphiti's `EntityNode`/`EntityEdge` — those are the storage
  models. A custom type describes only the *extra attributes* the LLM should
  pull out; `uuid`, `name`, `group_id`, `summary`, `created_at` come from the
  base node and must not be redeclared.
- The class docstring is fed to the extraction LLM as the type's definition,
  so it is prompt text, not decoration. Each one below is written to be read
  by a model deciding "is this thing one of these?".
- `edge_type_map` says which edge types may connect which entity types.
  Without it, add_episode defaults to `{('Entity','Entity'): [...]}` — every
  edge type allowed between everything, which is the permissive setting we
  want during a spike.

Field-design rule (implementation plan §5.1): lifecycle stage, region, and
domain nuance are *properties*, never new node types. `lifecycle_stage` and
`subtype` below are what keep the schema from needing a redesign per vertical.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Entity types
# ---------------------------------------------------------------------------


class Organization(BaseModel):
    """A company, subsidiary, business unit, department, or named team."""

    org_type: str | None = Field(
        default=None,
        description="Kind of unit, e.g. 'company', 'subsidiary', 'department', 'team'.",
    )


class Product(BaseModel):
    """
    A product, platform, system, component, or hardware part that the company
    builds, sells, or fits — including named sub-assemblies and sensor models.
    """

    subtype: str | None = Field(
        default=None,
        description=(
            "Domain sub-classification, e.g. 'vehicle_platform', 'sensor', "
            "'ecu', 'software_platform', 'financial_module'."
        ),
    )
    identifier: str | None = Field(
        default=None,
        description="Part number, model code, or SKU exactly as written in the source.",
    )


class Capability(BaseModel):
    """
    A functional capability or feature of a product — something the product
    can do, as opposed to a component it is made of.
    """

    subtype: str | None = Field(
        default=None,
        description=(
            "Domain sub-classification, e.g. 'safety_feature', 'driver_assistance', "
            "'financial_module'."
        ),
    )
    status: str | None = Field(
        default=None,
        description=(
            "Availability as stated in this document, e.g. 'certified', 'in_evaluation', "
            "'out_of_scope', 'deferred'."
        ),
    )


class Process(BaseModel):
    """A business process, workflow, test programme, or operating procedure."""

    subtype: str | None = Field(
        default=None,
        description="e.g. 'validation', 'manufacturing', 'approval', 'onboarding'.",
    )


class Requirement(BaseModel):
    """
    A stated rule, specification, threshold, or constraint — typically
    something with a number attached that a product must satisfy.
    """

    value: str | None = Field(
        default=None,
        description="The specified value with its unit, exactly as written, e.g. '1.8 m'.",
    )


class Policy(BaseModel):
    """
    An internal policy, external standard, or regulation that governs
    something — e.g. a safety standard, a design rule, a financial regulation.
    """

    issuing_body: str | None = Field(
        default=None, description="Organisation that issues or administers the policy."
    )
    jurisdiction: str | None = Field(
        default=None, description="Where it applies, e.g. 'Malaysia', 'UK', 'EU'."
    )


class Document(BaseModel):
    """
    A source document as a first-class thing in its own right — a
    specification, release note, contract, or SOP that other facts cite.
    """

    lifecycle_stage: str | None = Field(
        default=None,
        description="Lifecycle stage of the document: 'GL' (at launch) or 'AGL' (after launch).",
    )
    version: str | None = Field(default=None, description="Version string if stated.")


class Event(BaseModel):
    """A dated occurrence: a go-live, a software release, a milestone."""

    lifecycle_stage: str | None = Field(
        default=None, description="'GL' or 'AGL' where the source makes it clear."
    )
    occurred_on: str | None = Field(
        default=None, description="Date as written in the source document."
    )


ENTITY_TYPES: dict[str, type[BaseModel]] = {
    "Organization": Organization,
    "Product": Product,
    "Capability": Capability,
    "Process": Process,
    "Requirement": Requirement,
    "Policy": Policy,
    "Document": Document,
    "Event": Event,
}


# ---------------------------------------------------------------------------
# Edge types
# ---------------------------------------------------------------------------


class PART_OF(BaseModel):
    """Structural containment: a component is part of a product, a team is part of an org."""


class IMPLEMENTS(BaseModel):
    """A product or component provides or realises a capability."""


class DEPENDS_ON(BaseModel):
    """One capability, process, or requirement cannot function without another."""


class GOVERNED_BY(BaseModel):
    """A capability, process, or product is constrained by a policy or requirement."""

    compliance_status: str | None = Field(
        default=None, description="e.g. 'compliant', 'pending', 'not_certified'."
    )


class OWNED_BY(BaseModel):
    """An organisational unit is responsible for a product, process, or document."""


class SUPERSEDES(BaseModel):
    """
    One document, fact, or version replaces an earlier one. This is how a
    GL -> AGL revision is expressed without GL/AGL being an entity type.
    """

    reason: str | None = Field(
        default=None, description="Why the replacement happened, if the source says."
    )


class MENTIONED_IN(BaseModel):
    """An entity is referenced in a document, possibly only in passing."""


class RELATED_TO(BaseModel):
    """
    Deliberate catch-all for a real relationship that does not fit the types
    above. Keep it: one honest 'unclassified but real' edge is better than
    force-fitting a relationship into a type it does not belong in (§5.1).
    """


EDGE_TYPES: dict[str, type[BaseModel]] = {
    "PART_OF": PART_OF,
    "IMPLEMENTS": IMPLEMENTS,
    "DEPENDS_ON": DEPENDS_ON,
    "GOVERNED_BY": GOVERNED_BY,
    "OWNED_BY": OWNED_BY,
    "SUPERSEDES": SUPERSEDES,
    "MENTIONED_IN": MENTIONED_IN,
    "RELATED_TO": RELATED_TO,
}

# Permissive during the spike: any of the eight edge types may connect any
# pair of entities. Tightening this is a DOC-18 decision to make once the
# spike shows which combinations the extractor actually produces.
EDGE_TYPE_MAP: dict[tuple[str, str], list[str]] = {
    ("Entity", "Entity"): list(EDGE_TYPES.keys()),
}
