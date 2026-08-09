"""Cross-region entity resolution helpers."""

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_ALIAS_PATH = Path(__file__).with_name("aliases.yaml")
DEFAULT_MERGE_REVIEW_QUEUE_PATH = Path("eval/merge_review_queue.jsonl")


def normalize_alias(value: str) -> str:
    """Normalize alias strings for deterministic case-insensitive lookup."""
    return re.sub(r"\s+", " ", value.strip().casefold())


class AliasRegistry:
    """Curated synonym → canonical name map for cross-region entity resolution."""

    def __init__(self, aliases: dict[str, str] | None = None) -> None:
        self.aliases: dict[str, str] = {
            normalize_alias(alias): canonical for alias, canonical in (aliases or {}).items()
        }

    @classmethod
    def load_from_yaml(cls, path: Path | str = DEFAULT_ALIAS_PATH) -> "AliasRegistry":
        alias_path = Path(path)
        if not alias_path.exists():
            return cls()

        try:
            import yaml

            raw = yaml.safe_load(alias_path.read_text(encoding="utf-8")) or {}
            return cls(raw.get("aliases", raw) or {})
        except ImportError:
            return cls(_load_simple_alias_yaml(alias_path))

    def lookup(self, candidate_name: str) -> str | None:
        """Return a canonical entity name for a known alias."""
        return self.aliases.get(normalize_alias(candidate_name))

    def add_alias(self, alias: str, canonical_name: str) -> None:
        """Add or update an alias in memory."""
        self.aliases[normalize_alias(alias)] = canonical_name


def _load_simple_alias_yaml(path: Path) -> dict[str, str]:
    aliases: dict[str, str] = {}
    in_aliases = False
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if line.strip() == "aliases: {}":
            return {}
        if line.strip() == "aliases:":
            in_aliases = True
            continue
        if in_aliases and ":" in line:
            key, value = line.split(":", 1)
            aliases[key.strip().strip("\"'")] = value.strip().strip("\"'")
    return aliases


@dataclass
class MergeReviewCandidate:
    """An unresolved or low-confidence entity merge candidate."""

    candidate_name: str
    entity_type: str
    proposed_canonical_name: str | None = None
    confidence: float | None = None
    reason: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


def log_merge_review_candidate(
    candidate: MergeReviewCandidate,
    path: Path | str = DEFAULT_MERGE_REVIEW_QUEUE_PATH,
) -> None:
    """Append a candidate entity merge to the review queue."""
    queue_path = Path(path)
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(candidate)
    payload["created_at"] = candidate.created_at.isoformat()
    with queue_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------
# TODO (DOC-21): Implement resolve_entity()
# ---------------------------------------------------------------------------


def resolve_entity(
    candidate_name: str,
    entity_type: str,
    registry: AliasRegistry | None = None,
    *,
    proposed_canonical_name: str | None = None,
    confidence: float | None = None,
    confidence_threshold: float = 0.88,
    review_queue_path: Path | str = DEFAULT_MERGE_REVIEW_QUEUE_PATH,
) -> str | None:
    """
    Attempt to resolve a candidate entity name to a canonical name.

    Returns None if no confident match is found (do NOT merge automatically).
    """
    active_registry = registry or AliasRegistry.load_from_yaml()
    alias_match = active_registry.lookup(candidate_name)
    if alias_match is not None:
        return alias_match

    if proposed_canonical_name and confidence is not None and confidence >= confidence_threshold:
        return proposed_canonical_name

    if proposed_canonical_name or confidence is not None:
        log_merge_review_candidate(
            MergeReviewCandidate(
                candidate_name=candidate_name,
                entity_type=entity_type,
                proposed_canonical_name=proposed_canonical_name,
                confidence=confidence,
                reason="below confidence threshold or missing alias",
            ),
            review_queue_path,
        )

    return None
