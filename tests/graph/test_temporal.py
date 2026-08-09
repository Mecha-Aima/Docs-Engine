import json
from dataclasses import dataclass, field

from knowledge_engine.graph.temporal import ConflictPolicy, apply_gl_agl_policy


@dataclass
class FakeEdge:
    uuid: str
    fact: str
    attributes: dict[str, object] = field(default_factory=dict)


def test_dispute_policy_marks_gl_edge_disputed() -> None:
    gl_edge = FakeEdge("gl-1", "GL fact")
    agl_edge = FakeEdge("agl-1", "AGL fact")

    apply_gl_agl_policy(gl_edge, agl_edge)

    assert gl_edge.attributes["disputed"] is True
    assert gl_edge.attributes["disputed_by"] == "agl-1"
    assert gl_edge.attributes["dispute_policy"] == "dispute"


def test_supersede_policy_leaves_edge_unchanged() -> None:
    gl_edge = FakeEdge("gl-1", "GL fact")
    agl_edge = FakeEdge("agl-1", "AGL fact")

    apply_gl_agl_policy(gl_edge, agl_edge, policy=ConflictPolicy.SUPERSEDE)

    assert gl_edge.attributes == {}


def test_defer_policy_logs_review_item(tmp_path) -> None:
    review_path = tmp_path / "conflicts.jsonl"
    gl_edge = FakeEdge("gl-1", "GL fact")
    agl_edge = FakeEdge("agl-1", "AGL fact")

    apply_gl_agl_policy(
        gl_edge,
        agl_edge,
        policy=ConflictPolicy.DEFER,
        review_log_path=review_path,
    )

    payload = json.loads(review_path.read_text(encoding="utf-8").strip())
    assert payload["policy"] == "defer"
    assert payload["gl_edge"]["uuid"] == "gl-1"
    assert payload["agl_edge"]["uuid"] == "agl-1"
    assert gl_edge.attributes == {}
