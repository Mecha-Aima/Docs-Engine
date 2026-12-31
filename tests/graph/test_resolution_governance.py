import json

from knowledge_engine.graph.governance import ProposedType, TypeReviewLog
from knowledge_engine.graph.resolution import AliasRegistry, resolve_entity


def test_alias_registry_resolves_case_insensitively() -> None:
    registry = AliasRegistry({"Collision Avoidance Module": "proximity_sensor_capability"})

    assert registry.lookup(" collision   avoidance module ") == "proximity_sensor_capability"
    assert registry.lookup("missing") is None


def test_alias_registry_loads_yaml(tmp_path) -> None:
    alias_path = tmp_path / "aliases.yaml"
    alias_path.write_text(
        'aliases:\n  "obstacle detection system": "proximity_sensor_capability"\n',
        encoding="utf-8",
    )

    registry = AliasRegistry.load_from_yaml(alias_path)

    assert registry.lookup("Obstacle Detection System") == "proximity_sensor_capability"


def test_resolve_entity_logs_low_confidence_candidate(tmp_path) -> None:
    queue_path = tmp_path / "merge_review.jsonl"
    result = resolve_entity(
        "side impact alert",
        "Capability",
        AliasRegistry(),
        proposed_canonical_name="proximity_sensor_capability",
        confidence=0.5,
        review_queue_path=queue_path,
    )

    assert result is None
    payload = json.loads(queue_path.read_text(encoding="utf-8").strip())
    assert payload["candidate_name"] == "side impact alert"
    assert payload["entity_type"] == "Capability"


def test_resolve_entity_returns_high_confidence_semantic_match() -> None:
    result = resolve_entity(
        "side approach detection",
        "Capability",
        AliasRegistry(),
        proposed_canonical_name="proximity_sensor_capability",
        confidence=0.95,
    )

    assert result == "proximity_sensor_capability"


def test_type_review_log_deduplicates_and_updates_status(tmp_path) -> None:
    log = TypeReviewLog(tmp_path / "governance.jsonl")
    log.log_proposed_type(ProposedType("entity", "Certification", "first example"))
    log.log_proposed_type(ProposedType("entity", "certification", "second example"))

    pending = log.list_pending()
    assert len(pending) == 1
    assert pending[0].frequency == 2
    assert "second example" in pending[0].example_text

    log.approve("Certification", canonical_name="Requirement")
    assert log.list_pending() == []

    payload = json.loads(
        (tmp_path / "governance.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert payload["status"] == "aliased"
    assert payload["reviewer_note"] == "Aliased to existing canonical type Requirement"


def test_type_review_log_rejects_type(tmp_path) -> None:
    log = TypeReviewLog(tmp_path / "governance.jsonl")
    log.log_proposed_type(ProposedType("edge", "UsesMagic", "bad edge"))

    log.reject("UsesMagic", "Not a stable relationship type")

    payload = json.loads((tmp_path / "governance.jsonl").read_text(encoding="utf-8").strip())
    assert payload["status"] == "rejected"
    assert payload["reviewer_note"] == "Not a stable relationship type"
