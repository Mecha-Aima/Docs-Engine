"""Schema helpers passed to Graphiti during episode ingestion."""

from copy import copy

from pydantic import BaseModel

from knowledge_engine.graph.schema.edges import EDGE_TYPE_CLASSES
from knowledge_engine.graph.schema.entities import ENTITY_TYPE_CLASSES

ENTITY_TYPES: dict[str, type[BaseModel]] = dict(ENTITY_TYPE_CLASSES)
EDGE_TYPES: dict[str, type[BaseModel]] = dict(EDGE_TYPE_CLASSES)

EDGE_TYPE_MAP: dict[tuple[str, str], list[str]] = {
    ("Product", "Product"): ["PartOf", "DependsOn", "RelatedTo"],
    ("Product", "Capability"): ["Implements", "DependsOn", "RelatedTo"],
    ("Capability", "Product"): ["PartOf", "DependsOn", "RelatedTo"],
    ("Capability", "Capability"): ["DependsOn", "RelatedTo"],
    ("Process", "Capability"): ["Implements", "DependsOn", "RelatedTo"],
    ("Process", "Requirement"): ["GovernedBy", "DependsOn", "RelatedTo"],
    ("Capability", "Requirement"): ["GovernedBy", "DependsOn", "RelatedTo"],
    ("Product", "Requirement"): ["GovernedBy", "DependsOn", "RelatedTo"],
    ("Requirement", "Policy"): ["GovernedBy", "RelatedTo"],
    ("Process", "Policy"): ["GovernedBy", "RelatedTo"],
    ("Product", "Policy"): ["GovernedBy", "RelatedTo"],
    ("Organization", "Product"): ["OwnedBy", "RelatedTo"],
    ("Organization", "Process"): ["OwnedBy", "RelatedTo"],
    ("Organization", "Document"): ["OwnedBy", "RelatedTo"],
    ("Document", "Document"): ["Supersedes", "RelatedTo"],
    ("Document", "Event"): ["MentionedIn", "RelatedTo"],
    ("Event", "Document"): ["MentionedIn", "Supersedes", "RelatedTo"],
    ("Entity", "Document"): ["MentionedIn", "RelatedTo"],
    ("Entity", "Entity"): ["RelatedTo"],
}


def get_entity_types() -> dict[str, type[BaseModel]]:
    """Return a shallow copy of the configured Graphiti entity types."""
    return copy(ENTITY_TYPES)


def get_edge_types() -> dict[str, type[BaseModel]]:
    """Return a shallow copy of the configured Graphiti edge types."""
    return copy(EDGE_TYPES)


def get_edge_type_map() -> dict[tuple[str, str], list[str]]:
    """Return a defensive copy of the configured Graphiti edge type map."""
    return {key: list(value) for key, value in EDGE_TYPE_MAP.items()}
