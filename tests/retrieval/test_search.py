"""
tests/retrieval/test_search.py  —  DOC-24
==========================================
Unit tests for KnowledgeSearcher (retrieval/search.py).

All tests use a fake Graphiti client — no DB, no API key required.
The mock search_() returns a MagicMock SearchResults object with .edges
and .edge_reranker_scores populated as needed.

Key behaviours under test:
  - search_() is called exactly twice (lexical BM25 + semantic cosine)
  - Both configs have BFS enabled (apply_hop_limit was called — DOC-26)
  - Both calls receive the correct group_ids
  - Lexical call receives the alias-expanded query (DOC-38)
  - Semantic call receives the original query unchanged
  - Scores are weighted RRF scores, not raw reranker scores (DOC-39)
  - Cross-region fallback fires on empty first-pass results (DOC-24)
  - is_cross_region flag is set correctly
"""

from unittest.mock import AsyncMock, MagicMock

import pytest
from graphiti_core.search.search_config import EdgeSearchMethod

from knowledge_engine.retrieval.search import KnowledgeSearcher, SearchResult

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_graphiti():
    client = MagicMock()
    client.search_ = AsyncMock()
    return client


def _make_results(edges: list, scores: list | None = None):
    """Build a minimal SearchResults mock."""
    r = MagicMock()
    r.edges = edges
    r.edge_reranker_scores = scores or [0.9] * len(edges)
    return r


def _make_edge(
    fact: str = "test fact", group_id: str = "AU", uuid: str = "uuid-1", attrs: dict | None = None
):
    e = MagicMock()
    e.fact = fact
    e.group_id = group_id
    e.uuid = uuid
    e.attributes = attrs or {}
    return e


# ---------------------------------------------------------------------------
# Helpers: inspect configs passed to search_()
# ---------------------------------------------------------------------------


def _get_config_for_call(mock_graphiti, call_index: int):
    """Return the SearchConfig passed to the nth search_() call."""
    return mock_graphiti.search_.call_args_list[call_index][1]["config"]


def _bfs_enabled_in_config(config) -> bool:
    """True if the edge_config includes the BFS search method."""
    ec = config.edge_config
    return ec is not None and EdgeSearchMethod.bfs in ec.search_methods


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_search_makes_two_calls(mock_graphiti):
    """DOC-24: exactly two search_() calls — one lexical, one semantic."""
    edge = _make_edge()
    mock_graphiti.search_.return_value = _make_results([edge])

    searcher = KnowledgeSearcher(mock_graphiti)
    results = await searcher.search("query", region="AU")

    assert mock_graphiti.search_.call_count == 2
    assert len(results) == 1
    assert isinstance(results[0], SearchResult)


@pytest.mark.asyncio
async def test_search_both_calls_use_target_region(mock_graphiti):
    """DOC-24: both calls are scoped to the requested region."""
    mock_graphiti.search_.return_value = _make_results([_make_edge()])

    searcher = KnowledgeSearcher(mock_graphiti)
    await searcher.search("query", region="AU")

    for call in mock_graphiti.search_.call_args_list:
        assert call[1]["group_ids"] == ["AU"]


@pytest.mark.asyncio
async def test_search_bfs_enabled_on_both_configs(mock_graphiti):
    """
    DOC-24 + DOC-26: apply_hop_limit() must be called on every config so
    BFS graph traversal is active and bounded.
    """
    mock_graphiti.search_.return_value = _make_results([_make_edge()])

    searcher = KnowledgeSearcher(mock_graphiti)
    await searcher.search("query", region="AU")

    lexical_cfg = _get_config_for_call(mock_graphiti, 0)
    semantic_cfg = _get_config_for_call(mock_graphiti, 1)

    assert _bfs_enabled_in_config(lexical_cfg), "BFS must be active on lexical config (DOC-26)"
    assert _bfs_enabled_in_config(semantic_cfg), "BFS must be active on semantic config (DOC-26)"


@pytest.mark.asyncio
async def test_search_bfs_depth_is_bounded(mock_graphiti):
    """DOC-26: bfs_max_depth must be set to the requested hop_limit."""
    mock_graphiti.search_.return_value = _make_results([_make_edge()])

    searcher = KnowledgeSearcher(mock_graphiti, hop_limit=1)
    await searcher.search("query", region="AU")

    lexical_cfg = _get_config_for_call(mock_graphiti, 0)
    assert lexical_cfg.edge_config.bfs_max_depth == 1


@pytest.mark.asyncio
async def test_search_relevance_score_is_rrf_not_raw(mock_graphiti):
    """
    DOC-39: relevance_score is a weighted RRF score, not a raw reranker score.
    When the same edge appears at rank 0 in both lists, the score equals
    lexical_weight/rank_const + semantic_weight/rank_const = 2.0 + 1.0 = 3.0
    (defaults: lexical=2.0, semantic=1.0, rank_const=1).
    """
    edge = _make_edge(uuid="u1")
    mock_graphiti.search_.return_value = _make_results([edge], scores=[0.95])

    searcher = KnowledgeSearcher(mock_graphiti)
    results = await searcher.search("query", region="AU")

    assert len(results) == 1
    # RRF score with defaults: 2.0/1 + 1.0/1 = 3.0  (not 0.95)
    assert results[0].relevance_score == pytest.approx(3.0)
    assert results[0].is_cross_region is False


@pytest.mark.asyncio
async def test_search_result_fields(mock_graphiti):
    """DOC-24: SearchResult fields are populated from edge attributes."""
    edge = _make_edge(
        fact="Battery capacity is 75 kWh",
        group_id="AU",
        uuid="edge-1",
        attrs={
            "source_document_id": "DOC-BATT-AU-2024",
            "lifecycle_stage": "GL",
            "page_range": [4, 5],
        },
    )
    mock_graphiti.search_.return_value = _make_results([edge])

    searcher = KnowledgeSearcher(mock_graphiti)
    results = await searcher.search("battery", region="AU")

    assert results[0].text == "Battery capacity is 75 kWh"
    assert results[0].source_document_id == "DOC-BATT-AU-2024"
    assert results[0].region == "AU"
    assert results[0].lifecycle_stage == "GL"
    assert results[0].page_range == [4, 5]


@pytest.mark.asyncio
async def test_search_no_region_searches_all_known_regions(mock_graphiti, monkeypatch):
    """DOC-24: region=None searches all known regions simultaneously."""

    class MockSettings:
        known_regions = ["AU", "MY", "UK", "IN"]

    monkeypatch.setattr("knowledge_engine.retrieval.search.get_settings", lambda: MockSettings())

    edge = _make_edge(group_id="UK", uuid="u-uk")
    mock_graphiti.search_.return_value = _make_results([edge])

    searcher = KnowledgeSearcher(mock_graphiti)
    results = await searcher.search("query", region=None)

    assert mock_graphiti.search_.call_count == 2
    for call in mock_graphiti.search_.call_args_list:
        assert call[1]["group_ids"] == ["AU", "MY", "UK", "IN"]

    assert results[0].region == "UK"
    assert results[0].is_cross_region is False


@pytest.mark.asyncio
async def test_search_cross_region_fallback(mock_graphiti, monkeypatch):
    """
    DOC-24: when a region-scoped search returns no results, the searcher
    retries across all known regions and marks results as cross-region.
    """

    class MockSettings:
        known_regions = ["AU", "MY", "UK", "IN"]

    monkeypatch.setattr("knowledge_engine.retrieval.search.get_settings", lambda: MockSettings())

    empty = _make_results([])
    fallback_edge = _make_edge(fact="cross region fact", group_id="MY", uuid="u-my")
    fallback = _make_results([fallback_edge])

    # First 2 calls (AU-scoped) return empty; next 2 (all-regions) return results.
    mock_graphiti.search_.side_effect = [empty, empty, fallback, fallback]

    searcher = KnowledgeSearcher(mock_graphiti)
    results = await searcher.search("query", region="AU")

    assert mock_graphiti.search_.call_count == 4

    # First two calls scoped to AU
    assert mock_graphiti.search_.call_args_list[0][1]["group_ids"] == ["AU"]
    assert mock_graphiti.search_.call_args_list[1][1]["group_ids"] == ["AU"]
    # Second two calls expand to all regions
    assert mock_graphiti.search_.call_args_list[2][1]["group_ids"] == ["AU", "MY", "UK", "IN"]
    assert mock_graphiti.search_.call_args_list[3][1]["group_ids"] == ["AU", "MY", "UK", "IN"]

    assert len(results) == 1
    assert results[0].text == "cross region fact"
    assert results[0].region == "MY"
    assert results[0].is_cross_region is True
    assert results[0].relevance_score > 0


@pytest.mark.asyncio
async def test_search_alias_expansion_in_lexical_call(mock_graphiti, monkeypatch):
    """
    DOC-38: the lexical (BM25) call receives the alias-expanded query.
    The semantic call receives the original query unchanged.
    """

    class MockSettings:
        known_regions = ["AU"]

    monkeypatch.setattr("knowledge_engine.config.get_settings", lambda: MockSettings())

    from knowledge_engine.graph.resolution import AliasRegistry

    mock_registry = AliasRegistry({"obstacle detection": "proximity_sensor_capability"})
    monkeypatch.setattr(
        "knowledge_engine.graph.resolution.AliasRegistry.load_from_yaml",
        lambda *a, **kw: mock_registry,
    )

    edge = _make_edge(uuid="u1")
    mock_graphiti.search_.return_value = _make_results([edge])

    searcher = KnowledgeSearcher(mock_graphiti)
    await searcher.search("I need obstacle detection info", region="AU")

    assert mock_graphiti.search_.call_count == 2

    lexical_kwargs = mock_graphiti.search_.call_args_list[0][1]
    semantic_kwargs = mock_graphiti.search_.call_args_list[1][1]

    # Lexical call must have the canonical name appended (DOC-38)
    assert "proximity_sensor_capability" in lexical_kwargs["query"]
    assert lexical_kwargs["query"].startswith("I need obstacle detection info")

    # Semantic call must be the raw query (no alias noise)
    assert semantic_kwargs["query"] == "I need obstacle detection info"


@pytest.mark.asyncio
async def test_search_lexical_call_uses_bm25(mock_graphiti):
    """DOC-38: the first search_() call must use EdgeSearchMethod.bm25."""
    mock_graphiti.search_.return_value = _make_results([_make_edge()])

    searcher = KnowledgeSearcher(mock_graphiti)
    await searcher.search("query", region="AU")

    lexical_cfg = _get_config_for_call(mock_graphiti, 0)
    ec = lexical_cfg.edge_config
    assert EdgeSearchMethod.bm25 in ec.search_methods, (
        "First call must include BM25 — this is Graphiti's native full-text index (DOC-38)"
    )


@pytest.mark.asyncio
async def test_search_semantic_call_uses_cosine(mock_graphiti):
    """DOC-24: the second search_() call must use cosine similarity."""
    mock_graphiti.search_.return_value = _make_results([_make_edge()])

    searcher = KnowledgeSearcher(mock_graphiti)
    await searcher.search("query", region="AU")

    semantic_cfg = _get_config_for_call(mock_graphiti, 1)
    ec = semantic_cfg.edge_config
    assert EdgeSearchMethod.cosine_similarity in ec.search_methods, (
        "Second call must include cosine similarity for semantic matching (DOC-24)"
    )


@pytest.mark.asyncio
async def test_search_base_configs_not_mutated(mock_graphiti):
    """
    DOC-26 / CLAUDE.md: apply_hop_limit() must return a copy, never mutate
    the module-level base recipes. Run two searches; if the base was mutated
    the second call would have a different search_methods list.
    """
    from knowledge_engine.retrieval.search import _LEXICAL_BASE, _SEMANTIC_BASE

    original_lex = list(_LEXICAL_BASE.edge_config.search_methods)
    original_sem = list(_SEMANTIC_BASE.edge_config.search_methods)

    mock_graphiti.search_.return_value = _make_results([_make_edge()])
    searcher = KnowledgeSearcher(mock_graphiti)

    await searcher.search("first query", region="AU")
    await searcher.search("second query", region="AU")

    assert list(_LEXICAL_BASE.edge_config.search_methods) == original_lex, (
        "_LEXICAL_BASE was mutated — apply_hop_limit must model_copy(deep=True)"
    )
    assert list(_SEMANTIC_BASE.edge_config.search_methods) == original_sem, (
        "_SEMANTIC_BASE was mutated — apply_hop_limit must model_copy(deep=True)"
    )
