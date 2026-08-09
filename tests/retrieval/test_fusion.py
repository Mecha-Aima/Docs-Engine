"""
Tests for DOC-39 (`retrieval/fusion.py`).

No FalkorDB, no API key, no populated graph — `fusion.py` is pure functions
over ranked lists, so everything here runs offline.

The most important test in this file is
`test_uniform_weights_match_graphiti_rrf_exactly`: it fuses the same input
through our `weighted_rrf` and through the real
`graphiti_core.search.search_utils.rrf` and asserts the orderings and scores
agree. That is what makes "weighted RRF is a strict generalisation" a checked
claim rather than a comment.
"""

import pytest
from graphiti_core.search.search_utils import rrf as graphiti_rrf

from knowledge_engine.retrieval.fusion import (
    DEFAULT_RANK_CONST,
    FusedResult,
    FusionStrategy,
    Signal,
    SignalWeights,
    describe_fusion,
    fuse_regions,
    weighted_rrf,
)

# ---------------------------------------------------------------------------
# Parity with graphiti's own rrf
# ---------------------------------------------------------------------------


def test_uniform_weights_match_graphiti_rrf_scores() -> None:
    """Uniform weights must reproduce graphiti_core's rrf score for score.

    Scores are the contract. If this fails, our fusion has diverged from the
    library and every value tuned via DOC-25/DOC-28 becomes untrustworthy.
    """
    lexical = ["a", "b", "c"]
    semantic = ["c", "a", "d"]
    graph = ["e", "c"]

    theirs_uuids, theirs_scores = graphiti_rrf([lexical, semantic, graph])
    ours = weighted_rrf(
        {Signal.LEXICAL: lexical, Signal.SEMANTIC: semantic, Signal.GRAPH: graph}
    )

    theirs = dict(zip(theirs_uuids, theirs_scores, strict=True))
    assert {r.uuid for r in ours} == set(theirs)
    for result in ours:
        assert result.score == pytest.approx(theirs[result.uuid])


def test_ordering_matches_graphiti_when_there_are_no_ties() -> None:
    lexical = ["a", "b", "c"]
    semantic = ["a", "b", "c"]

    theirs_uuids, _ = graphiti_rrf([lexical, semantic])
    ours = weighted_rrf({Signal.LEXICAL: lexical, Signal.SEMANTIC: semantic})

    assert [r.uuid for r in ours] == theirs_uuids


def test_ties_break_on_uuid_unlike_graphiti() -> None:
    """
    Documented, deliberate divergence.

    Graphiti's rrf sorts on score alone, so tied scores fall back to dict
    insertion order — implicitly "whichever search method surfaced it first",
    which shifts when search_methods change. We break ties on uuid so an
    identical query ranks identically every run, which is what DOC-28's
    recall@k / MRR need. A real tie shows up against the live graph in
    eval/verify_offline_graph.py.
    """
    # Both uuids sit at rank 0 of one list, so both score exactly 1.0.
    lists = {Signal.LEXICAL: ["zzz"], Signal.SEMANTIC: ["aaa"]}

    ours = weighted_rrf(lists)
    assert [r.score for r in ours] == [pytest.approx(1.0), pytest.approx(1.0)]
    assert [r.uuid for r in ours] == ["aaa", "zzz"], "tie broken on uuid, ascending"

    # Same scores as graphiti, and the tie is what makes order differ.
    _, theirs_scores = graphiti_rrf([["zzz"], ["aaa"]])
    assert sorted(r.score for r in ours) == sorted(theirs_scores)


def test_tie_break_is_stable_under_input_reordering() -> None:
    """Insertion order must not change our output; that is graphiti's weakness."""
    forward = weighted_rrf({Signal.LEXICAL: ["zzz"], Signal.SEMANTIC: ["aaa"]})
    reverse = weighted_rrf({Signal.SEMANTIC: ["aaa"], Signal.LEXICAL: ["zzz"]})
    assert [r.uuid for r in forward] == [r.uuid for r in reverse]


def test_our_rank_const_default_matches_graphiti() -> None:
    """A different default k would shift every score vs the library."""
    import inspect

    signature = inspect.signature(graphiti_rrf)
    assert signature.parameters["rank_const"].default == DEFAULT_RANK_CONST


# ---------------------------------------------------------------------------
# weighted_rrf core behaviour
# ---------------------------------------------------------------------------


def test_appearing_in_multiple_lists_beats_topping_one() -> None:
    """The whole point of RRF: agreement across signals outranks one strong hit."""
    results = weighted_rrf(
        {
            Signal.LEXICAL: ["solo", "shared"],
            Signal.SEMANTIC: ["shared", "other"],
            Signal.GRAPH: ["shared"],
        }
    )
    assert results[0].uuid == "shared"


def test_lexical_weight_can_outrank_semantic() -> None:
    """DOC-25's real lever: code/ID-heavy corpora need lexical > semantic.

    Both uuids sit at rank 0 of one list, so uniform weights tie and uuid
    ordering decides. Weighting lexical up must break that tie deliberately.
    """
    lists = {Signal.LEXICAL: ["zzz-code"], Signal.SEMANTIC: ["aaa-prose"]}

    uniform = weighted_rrf(lists)
    assert uniform[0].uuid == "aaa-prose", "uniform should tie and fall back to uuid order"

    lexical_heavy = weighted_rrf(lists, SignalWeights(lexical=3.0, semantic=1.0))
    assert lexical_heavy[0].uuid == "zzz-code"


def test_zero_weight_excludes_a_signal_entirely() -> None:
    results = weighted_rrf(
        {Signal.LEXICAL: ["keep"], Signal.SEMANTIC: ["drop"]},
        SignalWeights(semantic=0.0),
    )
    assert [r.uuid for r in results] == ["keep"]
    assert "semantic" not in results[0].contributions


def test_contributions_record_each_signal() -> None:
    results = weighted_rrf(
        {Signal.LEXICAL: ["x"], Signal.SEMANTIC: ["y", "x"]},
    )
    x = next(r for r in results if r.uuid == "x")
    assert set(x.contributions) == {"lexical", "semantic"}
    assert x.top_signal == "lexical", "rank 0 beats rank 1"


def test_duplicate_uuid_within_one_list_counts_once() -> None:
    """A signal listing the same edge twice must not double its own vote."""
    deduped = weighted_rrf({Signal.LEXICAL: ["a", "a", "b"]})
    single = weighted_rrf({Signal.LEXICAL: ["a", "b"]})

    assert [r.uuid for r in deduped] == [r.uuid for r in single]
    assert deduped[0].score == pytest.approx(single[0].score)


def test_limit_is_a_global_cap() -> None:
    results = weighted_rrf(
        {Signal.LEXICAL: ["a", "b", "c"], Signal.SEMANTIC: ["d", "e", "f"]},
        limit=2,
    )
    assert len(results) == 2


def test_limit_zero_returns_empty_not_everything() -> None:
    results = weighted_rrf({Signal.LEXICAL: ["a", "b"]}, limit=0)
    assert results == []


def test_min_score_filters_and_ranks_stay_contiguous() -> None:
    """DOC-28's MRR maths needs ranks with no holes after filtering."""
    results = weighted_rrf(
        {Signal.LEXICAL: ["top", "mid", "low"]},
        min_score=0.4,  # 1/1=1.0 keep, 1/2=0.5 keep, 1/3=0.33 drop
    )
    assert [r.uuid for r in results] == ["top", "mid"]
    assert [r.rank for r in results] == [0, 1]


def test_ranks_are_contiguous_and_ordered() -> None:
    results = weighted_rrf({Signal.LEXICAL: ["a", "b"], Signal.SEMANTIC: ["c"]})
    assert [r.rank for r in results] == list(range(len(results)))


def test_empty_input_returns_empty_list() -> None:
    assert weighted_rrf({}) == []
    assert weighted_rrf({Signal.LEXICAL: []}) == []


def test_output_is_deterministic_across_runs() -> None:
    """Eval metrics must not drift between identical runs."""
    lists = {Signal.LEXICAL: ["b", "a"], Signal.SEMANTIC: ["a", "b"]}
    first = [(r.uuid, r.score) for r in weighted_rrf(lists)]
    second = [(r.uuid, r.score) for r in weighted_rrf(lists)]
    assert first == second


def test_does_not_mutate_input_lists() -> None:
    lexical = ["a", "b"]
    before = list(lexical)
    weighted_rrf({Signal.LEXICAL: lexical})
    assert lexical == before


def test_larger_rank_const_flattens_position_advantage() -> None:
    tight = weighted_rrf({Signal.LEXICAL: ["a", "b"]}, rank_const=1)
    flat = weighted_rrf({Signal.LEXICAL: ["a", "b"]}, rank_const=60)

    tight_gap = tight[0].score - tight[1].score
    flat_gap = flat[0].score - flat[1].score
    assert flat_gap < tight_gap


def test_bare_string_is_rejected_not_fused_per_character() -> None:
    with pytest.raises(TypeError, match="is a str"):
        weighted_rrf({Signal.LEXICAL: "abc"})


def test_rank_const_below_one_rejected() -> None:
    """rank_const=0 would ZeroDivisionError on the first element."""
    with pytest.raises(ValueError, match="rank_const"):
        weighted_rrf({Signal.LEXICAL: ["a"]}, rank_const=0)


def test_negative_limit_rejected() -> None:
    with pytest.raises(ValueError, match="limit"):
        weighted_rrf({Signal.LEXICAL: ["a"]}, limit=-1)


def test_unknown_list_name_defaults_to_weight_one() -> None:
    """Fusing lists keyed by something other than Signal must not KeyError."""
    results = weighted_rrf({"some_recipe": ["a"], "another": ["b"]})
    assert len(results) == 2


# ---------------------------------------------------------------------------
# SignalWeights validation
# ---------------------------------------------------------------------------


def test_weights_need_not_sum_to_one() -> None:
    """Unlike DOC-25's original spec — rank contributions have no such rule."""
    weights = SignalWeights(lexical=2.0, semantic=1.0, graph=1.0)
    assert weights.weight_for("lexical") == 2.0


def test_negative_weight_rejected() -> None:
    with pytest.raises(ValueError, match="lexical"):
        SignalWeights(lexical=-1.0)


def test_all_zero_weights_rejected() -> None:
    with pytest.raises(ValueError, match="non-zero"):
        SignalWeights(lexical=0.0, semantic=0.0, graph=0.0)


def test_bool_weight_rejected() -> None:
    """bool is an int subclass; True as a weight is a caller bug."""
    with pytest.raises(TypeError, match="lexical"):
        SignalWeights(lexical=True)


def test_weights_are_frozen() -> None:
    import dataclasses

    with pytest.raises(dataclasses.FrozenInstanceError):
        SignalWeights().lexical = 5.0  # type: ignore[misc]


# ---------------------------------------------------------------------------
# fuse_regions — the SearchResults.merge gap
# ---------------------------------------------------------------------------


def test_interleaves_regions_instead_of_concatenating() -> None:
    """
    The gap this closes: SearchResults.merge only extends, so region order
    decides the ranking. AU's weak hit must not outrank UK's strong one just
    because AU was queried first.
    """
    fused = fuse_regions(
        {
            "AU": [("au-weak", 0.2)],
            "UK": [("uk-strong", 0.95)],
        },
        strategy=FusionStrategy.SCORE,
    )
    assert [r.uuid for r in fused] == ["uk-strong", "au-weak"]


def test_rrf_is_the_default_strategy() -> None:
    """Scores across FalkorDB databases are not comparable — rank is."""
    fused = fuse_regions({"AU": [("a", 0.1)], "UK": [("b", 0.9)]})
    # Both are rank 0 in their own region, so RRF ties them; SCORE would not.
    assert fused[0].score == pytest.approx(fused[1].score)


def test_region_appears_in_contributions() -> None:
    fused = fuse_regions({"AU": [("a", 0.5)], "UK": [("a", 0.4)]})
    (result,) = fused
    assert set(result.contributions) == {"AU", "UK"}


def test_same_fact_in_two_regions_is_not_duplicated() -> None:
    fused = fuse_regions({"AU": [("shared", 0.5)], "UK": [("shared", 0.4)]})
    assert len(fused) == 1


def test_score_strategy_keeps_the_best_score_for_a_shared_uuid() -> None:
    fused = fuse_regions(
        {"AU": [("shared", 0.4)], "UK": [("shared", 0.9)]},
        strategy=FusionStrategy.SCORE,
    )
    assert fused[0].score == pytest.approx(0.9)
    assert fused[0].contributions == {"UK": 0.9}


def test_shared_fact_outranks_single_region_fact_under_rrf() -> None:
    fused = fuse_regions(
        {
            "AU": [("shared", 0.5), ("au-only", 0.4)],
            "UK": [("shared", 0.5)],
        }
    )
    assert fused[0].uuid == "shared"


def test_limit_caps_cross_region_results() -> None:
    fused = fuse_regions(
        {"AU": [("a", 0.9), ("b", 0.8)], "UK": [("c", 0.7), ("d", 0.6)]},
        limit=3,
    )
    assert len(fused) == 3


def test_limit_caps_under_score_strategy_too() -> None:
    fused = fuse_regions(
        {"AU": [("a", 0.9), ("b", 0.8)], "UK": [("c", 0.7)]},
        strategy=FusionStrategy.SCORE,
        limit=2,
    )
    assert [r.uuid for r in fused] == ["a", "b"]


def test_empty_regions_return_empty() -> None:
    assert fuse_regions({}) == []
    assert fuse_regions({"AU": [], "MY": []}) == []


def test_region_with_no_hits_does_not_break_fusion() -> None:
    """The MY-absent fixture case: one region empty, others populated."""
    fused = fuse_regions({"MY": [], "AU": [("au-fact", 0.7)]})
    assert [r.uuid for r in fused] == ["au-fact"]


def test_strategy_accepts_a_plain_string() -> None:
    fused = fuse_regions({"AU": [("a", 0.5)]}, strategy="score")
    assert len(fused) == 1


def test_unknown_strategy_rejected() -> None:
    with pytest.raises(ValueError):
        fuse_regions({"AU": [("a", 0.5)]}, strategy="magic")


def test_fuse_regions_negative_limit_rejected() -> None:
    with pytest.raises(ValueError, match="limit"):
        fuse_regions({"AU": [("a", 0.5)]}, limit=-1)


def test_fused_result_is_frozen() -> None:
    import dataclasses

    (result,) = fuse_regions({"AU": [("a", 0.5)]})
    assert isinstance(result, FusedResult)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.score = 1.0  # type: ignore[misc]


# ---------------------------------------------------------------------------
# describe_fusion — eval logging
# ---------------------------------------------------------------------------


def test_describe_reports_setup_for_eval_logs() -> None:
    described = describe_fusion(
        {Signal.LEXICAL: ["a", "b"], Signal.SEMANTIC: ["b", "c"]},
        SignalWeights(lexical=2.0),
    )
    assert described["strategy"] == "rrf"
    assert described["lists"] == {"lexical": 2, "semantic": 2}
    assert described["weights"]["lexical"] == 2.0
    assert described["uniform_weights"] is False
    assert described["total_candidates"] == 3, "a, b, c deduped across lists"


def test_describe_flags_uniform_weights() -> None:
    described = describe_fusion({Signal.LEXICAL: ["a"]})
    assert described["uniform_weights"] is True
