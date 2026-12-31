"""
graph/temporal.py  —  DOC-20
==============================
GL/AGL conflict policy: decides what Graphiti does when an AGL episode
contradicts an existing GL fact, rather than simply extending it.

Graphiti handles temporal supersession automatically for straightforward
updates (a newer fact overwrites an older one's validity window). This
module handles the edge case that the implementation plan calls out
explicitly: a *genuine conflict* between GL and AGL facts about the
same entity/capability, where "later wins" is not enough.

Owner: teammate assigned to DOC-20.
Epic:  Graph/Mapping (DOC-14 through DOC-22)

What belongs here
-----------------
- ConflictPolicy enum: SUPERSEDE | DISPUTE | DEFER
    - SUPERSEDE: AGL fact closes the GL fact's validity window (Graphiti
      default — do nothing special, just let it happen)
    - DISPUTE: AGL fact is added, GL fact is marked with
      `disputed=True` property but kept visible; both appear when queried
    - DEFER: flag the pair for human review before either is promoted
      to the live graph (conservative, good for high-stakes facts)

- apply_gl_agl_policy(gl_edge, agl_edge, policy=ConflictPolicy.DISPUTE)
    Called from the graph ingestion path (NOT from pipeline.py — this
    is a graph-layer concern) after Graphiti has extracted an AGL episode
    and identified a contradiction with an existing GL edge.

- The default policy is DISPUTE (implementation plan §5.4):
    "an AGL fact supersedes a conflicting GL fact by default, but the
     superseded GL fact is marked 'disputed' rather than silently closed"
    This is a starting default — validate it against real conflicting
    documents in Phase 2 and adjust if needed.

Implementation note — how to detect a GL/AGL conflict
-------------------------------------------------------
Graphiti surfaces contradictions through its own invalidation callback.
Check whether the installed version exposes a hook (e.g., an
on_edge_invalidation callback or similar); if not, the detection logic
may need to run as a post-ingestion graph query that compares edge
validity windows across lifecycle_stage properties.

What does NOT belong here
--------------------------
- Cross-region entity resolution (separate problem) → resolution.py
- Schema type governance                            → governance.py

Key references
--------------
- Graphiti temporal edge management:
  https://help.getzep.com/graphiti (search "temporal")
- Implementation plan §5.4 (GL/AGL conflict rule)
- DOC-20 acceptance criteria
"""

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any, cast


class ConflictPolicy(Enum):
    """
    Controls what happens when an AGL episode contradicts a GL fact.
    See module docstring for details.
    """

    SUPERSEDE = "supersede"  # Let Graphiti's default temporal logic handle it
    DISPUTE = "dispute"  # Mark GL fact as disputed, keep both visible
    DEFER = "defer"  # Hold for human review before promoting either


@dataclass
class ConflictReviewItem:
    """A deferred GL/AGL conflict needing human review."""

    gl_edge: dict[str, Any]
    agl_edge: dict[str, Any]
    policy: str
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


def _edge_attributes(edge: Any) -> dict[str, Any]:
    if isinstance(edge, dict):
        attrs = edge.get("attributes")
        if not isinstance(attrs, dict):
            attrs = {}
            edge["attributes"] = attrs
        return cast(dict[str, Any], attrs)
    attributes = getattr(edge, "attributes", None)
    if attributes is None or not isinstance(attributes, dict):
        attributes = {}
        edge.attributes = attributes
    return cast(dict[str, Any], attributes)


def _edge_to_dict(edge: Any) -> dict[str, Any]:
    if isinstance(edge, dict):
        return {str(k): v for k, v in edge.items()}
    return {
        "uuid": getattr(edge, "uuid", None),
        "name": getattr(edge, "name", None),
        "fact": getattr(edge, "fact", None),
        "valid_at": str(getattr(edge, "valid_at", None)),
        "invalid_at": str(getattr(edge, "invalid_at", None)),
        "attributes": dict(getattr(edge, "attributes", {}) or {}),
    }


def _append_review_item(path: Path, item: ConflictReviewItem) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        payload = asdict(item)
        payload["created_at"] = item.created_at.isoformat()
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def _extract_lifecycle_stage(edge: Any) -> str | None:
    if not edge:
        return None
    attrs = _edge_attributes(edge)
    if attrs.get("lifecycle_stage"):
        return str(attrs["lifecycle_stage"]).upper()

    source_desc = None
    if isinstance(edge, dict):
        source_desc = edge.get("source_description")
    else:
        source_desc = getattr(edge, "source_description", None)

    if source_desc:
        try:
            from knowledge_engine.mcp.provenance import decode_provenance

            prov = decode_provenance(source_desc)
            if prov and prov.lifecycle_stage:
                return cast(str, prov.lifecycle_stage).upper()
        except Exception:
            pass
    return None


def apply_gl_agl_policy(
    gl_edge: Any,
    agl_edge: Any,
    policy: ConflictPolicy = ConflictPolicy.DISPUTE,
    review_log_path: Path | str = "eval/gl_agl_conflict_review.jsonl",
) -> None:
    """
    Apply the configured GL/AGL conflict policy to a detected contradiction.
    """
    gl_stage = _extract_lifecycle_stage(gl_edge)
    agl_stage = _extract_lifecycle_stage(agl_edge)

    # Only apply GL/AGL conflict policy if both edges explicitly carry compatible lifecycle context
    if not gl_stage or not agl_stage:
        return

    if gl_stage not in ("GL", "AGL") or agl_stage not in ("GL", "AGL"):
        return

    if policy is ConflictPolicy.SUPERSEDE:
        return

    if policy is ConflictPolicy.DISPUTE:
        attributes = _edge_attributes(gl_edge)
        attributes["disputed"] = True
        attributes["disputed_by"] = getattr(agl_edge, "uuid", None) or (
            agl_edge.get("uuid") if isinstance(agl_edge, dict) else None
        )
        attributes["dispute_policy"] = policy.value
        return

    _append_review_item(
        Path(review_log_path),
        ConflictReviewItem(
            gl_edge=_edge_to_dict(gl_edge),
            agl_edge=_edge_to_dict(agl_edge),
            policy=policy.value,
        ),
    )
