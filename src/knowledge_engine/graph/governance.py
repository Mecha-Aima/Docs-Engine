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

from dataclasses import dataclass, field
from datetime import datetime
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
    proposed_at: datetime = field(default_factory=datetime.utcnow)


class TypeReviewLog:
    """Persistent log of proposed schema types awaiting human review."""

    # TODO (DOC-22): implement with a JSONL backend
    # Suggested file: Path("eval/governance_log.jsonl")
    # Make the path configurable via config.py so tests can redirect it.

    def log_proposed_type(self, proposed_type: ProposedType) -> None:
        """Append a newly observed type candidate to the review log."""
        # TODO (DOC-22): implement
        raise NotImplementedError

    def list_pending(self) -> list[ProposedType]:
        """Return all ProposedTypes with status == 'pending'."""
        # TODO (DOC-22): implement
        raise NotImplementedError

    def approve(self, name: str, canonical_name: str | None = None) -> None:
        """
        Promote a pending type to 'approved'.

        If canonical_name is given, alias the proposed name to an existing
        type in graph/schema/ instead of creating a new vocabulary entry.
        """
        # TODO (DOC-22): implement; if aliasing, update resolution.AliasRegistry
        raise NotImplementedError

    def reject(self, name: str, note: str) -> None:
        """Mark a proposed type as rejected with a reviewer note."""
        # TODO (DOC-22): implement
        raise NotImplementedError
