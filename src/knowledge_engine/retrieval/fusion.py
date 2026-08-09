"""
retrieval/fusion.py  —  DOC-39
================================
Fusion and re-ranking across lexical, semantic, and graph signals, and
across regions.

Scope, after verifying graphiti-core 0.29.3
-------------------------------------------
Graphiti already fuses the three retrieval signals internally: `search_()`
runs `edge_fulltext_search` (lexical/BM25), `edge_similarity_search`
(semantic/cosine) and `edge_bfs_search` (graph) and combines them with
`search_utils.rrf`. Re-implementing that would be duplicate work.

Two things it does NOT do, which is what this module is for:

1. **Its RRF is unweighted.** `rrf(results, rank_const, min_score)` gives
   every signal an identical `1 / (rank + k)` contribution. There is no
   per-signal lever anywhere in the package. `weighted_rrf` below is the
   weighted generalisation — and it is where DOC-25's `weights.yaml`
   becomes implementable: weights apply to *rank contributions*, not to
   scores (score-level weights genuinely do not exist in Graphiti).

2. **Multi-region results are never globally re-ranked.** On FalkorDB each
   `group_id` is a separate database, so `handle_multiple_group_ids` fans
   out per graph and merges with `SearchResults.merge`, which only
   *extends* the lists. A 4-region search returns four concatenated
   per-region ranked lists in region order. `fuse_regions` re-ranks them
   into one ordering and applies the `max_results` cap DOC-24 documents.

Why cross-region fusion is rank-based by default
------------------------------------------------
Relevance scores from different FalkorDB databases are not comparable:
each region is a distinct corpus with its own BM25 term statistics, so a
0.9 in a 2-episode graph does not mean what a 0.9 means in a 40-episode
graph. Ranks survive that; raw scores do not. `FusionStrategy.SCORE` is
offered for the single-corpus case, but RRF is the default for a reason.

Design constraints (CLAUDE.md)
-----------------------------
- Pure functions over ranked lists. No Graphiti import, no driver, no
  `config.py` import — so this is fully unit-testable with no DB and no
  API key, the same way `traversal.py` is.
- Never mutate an input list or mapping.
- Deterministic: ties break on a stable key so eval runs are reproducible
  and DOC-28's metrics don't drift between identical runs.

Owner: ABD (DOC-39).  Consumed by: `search.py` (DOC-24), `eval/` (DOC-28).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, StrEnum

DEFAULT_RANK_CONST = 1
"""Graphiti's `rrf` default. Kept identical so unweighted output matches."""


def _label(name: object) -> str:
    """Normalise a ranked-list key to its plain string name.

    Ranked lists may be keyed by a `Signal`, a region code, or a recipe
    name, and `contributions` keys plus weight lookup must read the same
    either way. `.value` covers the enum case; `str` covers the rest.
    """
    return name.value if isinstance(name, Enum) else str(name)


class Signal(StrEnum):
    """The three retrieval signals Graphiti exposes as separate searches."""

    LEXICAL = "lexical"
    SEMANTIC = "semantic"
    GRAPH = "graph"


class FusionStrategy(StrEnum):
    """How to combine several ranked lists into one."""

    RRF = "rrf"
    """Rank-based. Correct across non-comparable corpora (the default)."""

    SCORE = "score"
    """Sort by raw score. Only valid within a single comparable corpus."""


@dataclass(frozen=True)
class SignalWeights:
    """
    Relative weight of each signal's rank contribution.

    Weights are relative, not required to sum to 1.0 — `(2, 1, 1)` means
    lexical counts double. This is deliberately unlike DOC-25's original
    `weights.yaml` spec, which required a sum of 1.0 because it assumed
    score blending; rank contributions have no such constraint.

    Enterprise technical corpora are heavy in part numbers and document
    codes, which embeddings handle measurably worse than prose, so
    `lexical > semantic` is the expected tuned direction.
    """

    lexical: float = 1.0
    semantic: float = 1.0
    graph: float = 1.0

    def __post_init__(self) -> None:
        for name in ("lexical", "semantic", "graph"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} weight must be a number, got {type(value).__name__}")
            if value < 0:
                raise ValueError(f"{name} weight must be >= 0, got {value}")
        if self.lexical == self.semantic == self.graph == 0:
            raise ValueError("at least one signal weight must be non-zero")

    def weight_for(self, signal: object) -> float:
        """Weight for a signal name. Unknown names get 1.0, never a KeyError.

        Callers may fuse lists keyed by something other than `Signal` (per
        region, per recipe). Defaulting keeps `weighted_rrf` general.
        """
        return float(getattr(self, _label(signal), 1.0))


@dataclass(frozen=True)
class FusedResult:
    """
    One entry in a fused ranking.

    `contributions` records what each input list added, so DOC-28 can say
    *why* a result ranked where it did instead of reporting a bare number.
    """

    uuid: str
    score: float
    rank: int
    contributions: dict[str, float]

    @property
    def top_signal(self) -> str | None:
        """The input list that contributed most. Useful for eval reports."""
        if not self.contributions:
            return None
        return max(self.contributions.items(), key=lambda kv: (kv[1], kv[0]))[0]


def weighted_rrf(
    ranked_lists: Mapping[str, Sequence[str]],
    weights: SignalWeights | None = None,
    rank_const: int = DEFAULT_RANK_CONST,
    min_score: float = 0.0,
    limit: int | None = None,
) -> list[FusedResult]:
    """
    Weighted Reciprocal Rank Fusion over named ranked lists.

    Each list contributes `weight / (position + rank_const)` per uuid, so a
    uuid appearing high in several lists outranks one that tops a single
    list.

    Relationship to `graphiti_core.search.search_utils.rrf`
    ------------------------------------------------------
    With all weights 1.0 the **scores are identical**, so weighting is a
    strict generalisation and cannot silently change a tuned score.

    Ordering differs in one case: **ties**. Graphiti sorts on score alone
    (`key=lambda term: term[1]`), so equal scores fall back to dict
    insertion order — i.e. whichever search method happened to surface the
    uuid first. That is implicit and shifts if the set of search methods
    changes. This function breaks ties on uuid instead, so an identical
    query gives an identical ordering run to run. Verified against a real
    graph in `eval/verify_offline_graph.py`, where a genuine tie occurs.

    DOC-28 needs reproducible recall@k / MRR, so the explicit tie-break is
    deliberate, not an accident of implementation.

    Args:
        ranked_lists: name -> uuids in descending relevance. Names are
            usually `Signal` values but any label works (see
            `SignalWeights.weight_for`).
        weights: relative rank-contribution weights. None means uniform.
        rank_const: RRF smoothing constant `k`. Larger flattens the
            advantage of top positions. Must be >= 1; 0 would divide by
            zero on the first element.
        min_score: drop fused entries scoring below this.
        limit: keep at most this many results (applied last, so it is a
            true global cap).

    Returns:
        `FusedResult` list, descending by score. Ties break on uuid so
        repeated runs over identical input give identical output.

    Raises:
        TypeError: a ranked list is a bare `str` (a common mistake — a
            string is a sequence of characters and would silently fuse
            per-letter).
        ValueError: `rank_const` < 1 or `limit` < 0.
    """
    if rank_const < 1:
        raise ValueError(f"rank_const must be >= 1, got {rank_const}")
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be >= 0, got {limit}")
    if limit == 0:
        return []  # checked up front; the append loop below tests after adding

    weights = weights or SignalWeights()

    scores: dict[str, float] = defaultdict(float)
    contributions: dict[str, dict[str, float]] = defaultdict(dict)

    for name, uuids in ranked_lists.items():
        if isinstance(uuids, str):
            raise TypeError(
                f"ranked_lists[{name!r}] is a str; pass a list of uuids "
                "(a str would be fused character by character)"
            )
        weight = weights.weight_for(name)
        if weight == 0:
            continue
        label = _label(name)
        seen: set[str] = set()
        for position, uuid in enumerate(uuids):
            if uuid in seen:
                continue  # a duplicate inside one list must not double-count
            seen.add(uuid)
            contribution = weight / (position + rank_const)
            scores[uuid] += contribution
            contributions[uuid][label] = contribution

    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))

    fused: list[FusedResult] = []
    for uuid, score in ordered:
        if score < min_score:
            continue
        # rank is the position in the returned list, so min_score filtering
        # never leaves gaps for DOC-28's recall@k / MRR maths to trip over.
        fused.append(
            FusedResult(
                uuid=uuid,
                score=score,
                rank=len(fused),
                contributions=dict(contributions[uuid]),
            )
        )
        if limit is not None and len(fused) >= limit:
            break

    return fused


def fuse_regions(
    per_region: Mapping[str, Sequence[tuple[str, float]]],
    strategy: FusionStrategy | str = FusionStrategy.RRF,
    limit: int | None = None,
    rank_const: int = DEFAULT_RANK_CONST,
) -> list[FusedResult]:
    """
    Re-rank per-region result lists into one global ordering.

    This closes the gap `SearchResults.merge` leaves: it only extends the
    lists, so a cross-region search hands back each region's ranking
    concatenated in region order, never interleaved. Without this, "top 3
    results" means "top 3 of whichever region sorted first".

    Args:
        per_region: region code -> `(uuid, score)` pairs in that region's
            own descending order, exactly as one `search_()` call returns.
        strategy: `RRF` (default) fuses on rank, which is the correct
            choice because each region is a separate FalkorDB database with
            its own BM25 statistics and therefore non-comparable scores.
            `SCORE` sorts on raw score and is only valid when the inputs
            share one corpus.
        limit: global cap on returned results (DOC-24's `max_results`).
        rank_const: passed through to `weighted_rrf` when strategy is RRF.

    Returns:
        `FusedResult` list, descending. `contributions` is keyed by region,
        so a caller can see which regions surfaced each result.

    Raises:
        ValueError: unknown strategy, or `limit` < 0.
    """
    strategy = FusionStrategy(strategy)
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be >= 0, got {limit}")

    if strategy is FusionStrategy.RRF:
        # Region names are not Signal names, so weight_for() returns 1.0 for
        # each — every region gets an equal say, which is what a
        # cross-region question wants. Regional priority belongs in DOC-24,
        # not here.
        ranked = {region: [uuid for uuid, _ in pairs] for region, pairs in per_region.items()}
        return weighted_rrf(ranked, rank_const=rank_const, limit=limit)

    flat: list[tuple[str, str, float]] = [
        (uuid, region, score) for region, pairs in per_region.items() for uuid, score in pairs
    ]
    # Keep the best score per uuid; the same fact can surface in two regions.
    best: dict[str, tuple[str, float]] = {}
    for uuid, region, score in flat:
        if uuid not in best or score > best[uuid][1]:
            best[uuid] = (region, score)

    ordered = sorted(best.items(), key=lambda kv: (-kv[1][1], kv[0]))
    fused = [
        FusedResult(uuid=uuid, score=score, rank=i, contributions={region: score})
        for i, (uuid, (region, score)) in enumerate(ordered)
    ]
    return fused[:limit] if limit is not None else fused


def describe_fusion(
    ranked_lists: Mapping[str, Sequence[str]],
    weights: SignalWeights | None = None,
    strategy: FusionStrategy | str = FusionStrategy.RRF,
) -> dict[str, object]:
    """
    Summarise a fusion setup for eval logs.

    Mirrors `traversal.describe_traversal` so DOC-28 can dump the whole
    retrieval configuration — hop bound and fusion setup — in one record
    and know exactly what produced a given score.
    """
    weights = weights or SignalWeights()
    return {
        "strategy": FusionStrategy(strategy).value,
        "lists": {_label(name): len(uuids) for name, uuids in ranked_lists.items()},
        "weights": {
            "lexical": weights.lexical,
            "semantic": weights.semantic,
            "graph": weights.graph,
        },
        "uniform_weights": weights.lexical == weights.semantic == weights.graph,
        "total_candidates": len({u for uuids in ranked_lists.values() for u in uuids}),
    }
