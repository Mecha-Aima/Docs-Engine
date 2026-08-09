"""Tests for retrieval/traversal.py — DOC-26 (bounded graph traversal)."""

import logging

import pytest
from graphiti_core.search.search_config import (
    EdgeSearchMethod,
    NodeSearchMethod,
    SearchConfig,
)
from graphiti_core.search.search_config_recipes import (
    COMBINED_HYBRID_SEARCH_RRF,
    EDGE_HYBRID_SEARCH_RRF,
    NODE_HYBRID_SEARCH_RRF,
)
from graphiti_core.search.search_utils import MAX_SEARCH_DEPTH

from knowledge_engine.retrieval.traversal import (
    DEFAULT_HOP_LIMIT,
    MAX_ALLOWED_HOPS,
    MIN_HOP_LIMIT,
    HopLimitConfig,
    apply_hop_limit,
    describe_traversal,
    resolve_hop_limit,
)

# --- resolve_hop_limit -------------------------------------------------------


def test_none_resolves_to_default() -> None:
    assert resolve_hop_limit(None) == DEFAULT_HOP_LIMIT


def test_in_range_value_passes_through() -> None:
    assert resolve_hop_limit(1) == 1
    assert resolve_hop_limit(MAX_ALLOWED_HOPS) == MAX_ALLOWED_HOPS


def test_above_ceiling_is_capped_with_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        assert resolve_hop_limit(99) == MAX_ALLOWED_HOPS
    assert "capping" in caplog.text.lower()


def test_below_floor_is_raised_with_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        assert resolve_hop_limit(0) == MIN_HOP_LIMIT
    assert "minimum" in caplog.text.lower()


def test_non_int_hop_limit_is_rejected() -> None:
    with pytest.raises(TypeError):
        resolve_hop_limit("2")  # type: ignore[arg-type]


def test_bool_is_rejected_rather_than_coerced_to_int() -> None:
    # bool subclasses int; True would silently mean "1 hop".
    with pytest.raises(TypeError):
        resolve_hop_limit(True)  # type: ignore[arg-type]


def test_custom_config_bounds_are_honoured() -> None:
    config = HopLimitConfig(default_hop_limit=1, max_allowed_hops=2)
    assert resolve_hop_limit(None, config) == 1
    assert resolve_hop_limit(3, config) == 2


def test_ceiling_cannot_exceed_graphiti_max_search_depth() -> None:
    with pytest.raises(ValueError, match="MAX_SEARCH_DEPTH"):
        HopLimitConfig(default_hop_limit=1, max_allowed_hops=MAX_SEARCH_DEPTH + 1)


def test_default_above_ceiling_is_rejected() -> None:
    with pytest.raises(ValueError):
        HopLimitConfig(default_hop_limit=3, max_allowed_hops=2)


# --- apply_hop_limit ---------------------------------------------------------


def test_sets_bfs_max_depth_on_edge_config() -> None:
    bounded = apply_hop_limit(EDGE_HYBRID_SEARCH_RRF, 2)
    assert bounded.edge_config is not None
    assert bounded.edge_config.bfs_max_depth == 2


def test_enables_bfs_method_otherwise_depth_is_ignored() -> None:
    # The stock RRF recipe has no bfs method, so bfs_max_depth alone is inert.
    assert EdgeSearchMethod.bfs not in EDGE_HYBRID_SEARCH_RRF.edge_config.search_methods

    bounded = apply_hop_limit(EDGE_HYBRID_SEARCH_RRF, 2)
    assert EdgeSearchMethod.bfs in bounded.edge_config.search_methods


def test_does_not_mutate_the_shared_recipe() -> None:
    before = list(EDGE_HYBRID_SEARCH_RRF.edge_config.search_methods)
    before_depth = EDGE_HYBRID_SEARCH_RRF.edge_config.bfs_max_depth

    apply_hop_limit(EDGE_HYBRID_SEARCH_RRF, 1)

    assert EDGE_HYBRID_SEARCH_RRF.edge_config.search_methods == before
    assert EDGE_HYBRID_SEARCH_RRF.edge_config.bfs_max_depth == before_depth


def test_returns_a_new_object() -> None:
    bounded = apply_hop_limit(EDGE_HYBRID_SEARCH_RRF, 2)
    assert bounded is not EDGE_HYBRID_SEARCH_RRF


def test_bounds_node_config() -> None:
    bounded = apply_hop_limit(NODE_HYBRID_SEARCH_RRF, 3)
    assert bounded.node_config is not None
    assert bounded.node_config.bfs_max_depth == 3
    assert NodeSearchMethod.bfs in bounded.node_config.search_methods


def test_bounds_both_edge_and_node_on_combined_recipe() -> None:
    bounded = apply_hop_limit(COMBINED_HYBRID_SEARCH_RRF, 2)
    assert bounded.edge_config.bfs_max_depth == 2
    assert bounded.node_config.bfs_max_depth == 2


def test_none_hop_limit_applies_default() -> None:
    bounded = apply_hop_limit(EDGE_HYBRID_SEARCH_RRF)
    assert bounded.edge_config.bfs_max_depth == DEFAULT_HOP_LIMIT


def test_excessive_hop_limit_is_capped_in_config() -> None:
    bounded = apply_hop_limit(EDGE_HYBRID_SEARCH_RRF, 100)
    assert bounded.edge_config.bfs_max_depth == MAX_ALLOWED_HOPS


def test_bfs_not_added_twice_when_already_present() -> None:
    once = apply_hop_limit(EDGE_HYBRID_SEARCH_RRF, 2)
    twice = apply_hop_limit(once, 2)
    assert twice.edge_config.search_methods.count(EdgeSearchMethod.bfs) == 1


def test_enable_bfs_false_leaves_methods_untouched() -> None:
    bounded = apply_hop_limit(EDGE_HYBRID_SEARCH_RRF, 2, enable_bfs=False)
    assert EdgeSearchMethod.bfs not in bounded.edge_config.search_methods
    assert bounded.edge_config.bfs_max_depth == 2


def test_other_recipe_settings_are_preserved() -> None:
    bounded = apply_hop_limit(EDGE_HYBRID_SEARCH_RRF, 2)
    assert bounded.edge_config.reranker == EDGE_HYBRID_SEARCH_RRF.edge_config.reranker
    assert bounded.edge_config.sim_min_score == EDGE_HYBRID_SEARCH_RRF.edge_config.sim_min_score
    assert bounded.limit == EDGE_HYBRID_SEARCH_RRF.limit
    # The original methods survive alongside the added bfs.
    for method in EDGE_HYBRID_SEARCH_RRF.edge_config.search_methods:
        assert method in bounded.edge_config.search_methods


def test_config_without_edge_or_node_warns(caplog: pytest.LogCaptureFixture) -> None:
    empty = SearchConfig()
    with caplog.at_level(logging.WARNING):
        apply_hop_limit(empty, 2)
    assert "no traversal bound" in caplog.text.lower()


# --- describe_traversal ------------------------------------------------------


def test_describe_reports_disabled_bfs_on_stock_recipe() -> None:
    described = describe_traversal(EDGE_HYBRID_SEARCH_RRF)
    assert described["edge_bfs_enabled"] is False


def test_describe_reports_enabled_bfs_and_depth_after_bounding() -> None:
    described = describe_traversal(apply_hop_limit(COMBINED_HYBRID_SEARCH_RRF, 2))
    assert described["edge_bfs_enabled"] is True
    assert described["edge_bfs_max_depth"] == 2
    assert described["node_bfs_enabled"] is True
    assert described["node_bfs_max_depth"] == 2
