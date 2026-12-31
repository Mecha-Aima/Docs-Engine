"""
graph/governance.py  —  DOC-22
================================
New entity/edge type review log: any type that Graphiti's open extraction
surfaces that is NOT in the predefined schema (graph/schema/) is logged
here for human review before it gets promoted into the working vocabulary.

This is a deliberate early-project choice: prioritise graph correctness
over full automation. The implementation plan (§5.2) is explicit — automatic
schema evolution can be revisited once there is a track record of what
kinds of new types tend to appear.

Owner: teammate assigned to DOC-22.
Epic:  Graph/Mapping (DOC-14 through DOC-22)

What belongs here
-----------------
- ProposedType dataclass:
    - type_kind: Literal["entity", "edge"]
    - proposed_name: str         # what the LLM called it
    - example_text: str          # the episode text that triggered it
    - frequency: int             # how many episodes proposed this type
    - status: Literal["pending", "approved", "rejected", "aliased"]
    - reviewer_note: str | None
    - proposed_at: datetime

- TypeReviewLog: wraps a persistent store (JSONL file initially;
  upgradable to a DB table) with:
    - log_proposed_type(proposed_type: ProposedType)
    - list_pending() → list[ProposedType]
    - approve(name: str, canonical_name: str | None = None)
      # if canonical_name provided, creates an alias in resolution.py's
      # AliasRegistry instead of adding a new schema entry
    - reject(name: str, note: str)

- A CLI entrypoint (or at minimum a script) that prints pending types
  in a human-readable table, so reviewers don't need to open a raw JSONL.
  This can be a simple `python -m knowledge_engine.graph.governance review`
  command.

Storage path (suggested): eval/governance_log.jsonl
  - Keep it in eval/ (not src/) so it doesn't get shipped with the
    package but does get committed to version control for shared review.

What does NOT belong here
--------------------------
- Entity identity merges (same concept, different names) → resolution.py
- GL/AGL temporal conflicts                              → temporal.py

Key references
--------------
- Implementation plan §5.2 (Schema governance)
- DOC-22 acceptance criteria
"""

import argparse
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal


@dataclass
class ProposedType:
    """A candidate entity or edge type surfaced by open LLM extraction."""

    type_kind: Literal["entity", "edge"]
    proposed_name: str
    example_text: str
    frequency: int = 1
    status: Literal["pending", "approved", "rejected", "aliased"] = "pending"
    reviewer_note: str | None = None
    proposed_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class TypeReviewLog:
    """Persistent log of proposed schema types awaiting human review."""

    def __init__(self, path: Path | str = "eval/governance_log.jsonl") -> None:
        self.path = Path(path)

    def _read_all(self) -> list[ProposedType]:
        if not self.path.exists():
            return []
        items: list[ProposedType] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                payload = json.loads(line)
                payload["proposed_at"] = datetime.fromisoformat(payload["proposed_at"])
                items.append(ProposedType(**payload))
        return items

    def _write_all(self, items: list[ProposedType]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as handle:
            for item in items:
                payload = asdict(item)
                payload["proposed_at"] = item.proposed_at.isoformat()
                handle.write(json.dumps(payload, sort_keys=True) + "\n")

    def log_proposed_type(self, proposed_type: ProposedType) -> None:
        """Append a newly observed type candidate to the review log."""
        items = self._read_all()
        for item in items:
            if (
                item.type_kind == proposed_type.type_kind
                and item.proposed_name.casefold() == proposed_type.proposed_name.casefold()
            ):
                item.frequency += proposed_type.frequency
                if (
                    proposed_type.example_text
                    and proposed_type.example_text not in item.example_text
                ):
                    item.example_text = f"{item.example_text}\n---\n{proposed_type.example_text}"
                self._write_all(items)
                return
        items.append(proposed_type)
        self._write_all(items)

    def list_pending(self) -> list[ProposedType]:
        """Return all ProposedTypes with status == 'pending'."""
        return [item for item in self._read_all() if item.status == "pending"]

    def approve(self, name: str, canonical_name: str | None = None) -> None:
        """
        Promote a pending type to 'approved'.

        If canonical_name is given, alias the proposed name to an existing
        type in graph/schema/ instead of creating a new vocabulary entry.
        """
        items = self._read_all()
        for item in items:
            if item.proposed_name.casefold() == name.casefold():
                item.status = "aliased" if canonical_name else "approved"
                item.reviewer_note = (
                    f"Aliased to existing canonical type {canonical_name}"
                    if canonical_name
                    else "Approved for schema promotion"
                )
                self._write_all(items)
                return
        raise KeyError(f"No proposed type named {name!r}")

    def reject(self, name: str, note: str) -> None:
        """Mark a proposed type as rejected with a reviewer note."""
        items = self._read_all()
        for item in items:
            if item.proposed_name.casefold() == name.casefold():
                item.status = "rejected"
                item.reviewer_note = note
                self._write_all(items)
                return
        raise KeyError(f"No proposed type named {name!r}")


def _print_pending(path: str) -> None:
    pending = TypeReviewLog(path).list_pending()
    if not pending:
        print("No pending proposed schema types.")
        return
    for item in pending:
        print(f"{item.type_kind:6} {item.proposed_name:32} frequency={item.frequency}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Review pending Graphiti schema type proposals.")
    parser.add_argument("command", choices=["review"])
    parser.add_argument("--path", default="eval/governance_log.jsonl")
    args = parser.parse_args()
    if args.command == "review":
        _print_pending(args.path)


if __name__ == "__main__":
    main()
