from pydantic import BaseModel

from knowledge_engine.graph.schema import (
    EDGE_TYPE_MAP,
    EDGE_TYPES,
    ENTITY_TYPES,
    get_edge_type_map,
    get_edge_types,
    get_entity_types,
)

PROTECTED_ENTITY_FIELDS = {
    "uuid",
    "name",
    "group_id",
    "labels",
    "created_at",
    "summary",
    "attributes",
    "name_embedding",
}


def test_schema_exports_expected_entity_types() -> None:
    assert set(ENTITY_TYPES) == {
        "Organization",
        "Product",
        "Capability",
        "Process",
        "Requirement",
        "Policy",
        "Document",
        "Event",
    }
    assert all(issubclass(model, BaseModel) for model in ENTITY_TYPES.values())


def test_schema_exports_expected_edge_types() -> None:
    assert set(EDGE_TYPES) == {
        "PartOf",
        "Implements",
        "DependsOn",
        "GovernedBy",
        "OwnedBy",
        "Supersedes",
        "MentionedIn",
        "RelatedTo",
    }
    assert all(issubclass(model, BaseModel) for model in EDGE_TYPES.values())


def test_entity_types_do_not_use_graphiti_protected_fields() -> None:
    for model in ENTITY_TYPES.values():
        assert PROTECTED_ENTITY_FIELDS.isdisjoint(model.model_fields)


def test_edge_type_map_has_related_to_fallback() -> None:
    assert EDGE_TYPE_MAP[("Entity", "Entity")] == ["RelatedTo"]


def test_schema_helpers_return_defensive_copies() -> None:
    entity_types = get_entity_types()
    edge_types = get_edge_types()
    edge_type_map = get_edge_type_map()

    entity_types.clear()
    edge_types.clear()
    edge_type_map[("Entity", "Entity")].append("Bogus")

    assert get_entity_types()
    assert get_edge_types()
    assert get_edge_type_map()[("Entity", "Entity")] == ["RelatedTo"]
