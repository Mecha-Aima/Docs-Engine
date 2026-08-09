import pytest
from unittest.mock import AsyncMock, MagicMock
from knowledge_engine.retrieval.search import KnowledgeSearcher, SearchResult

@pytest.fixture
def mock_graphiti():
    client = MagicMock()
    client.search_ = AsyncMock()
    return client

@pytest.mark.asyncio
async def test_search_in_region(mock_graphiti):
    searcher = KnowledgeSearcher(mock_graphiti)
    
    mock_results = MagicMock()
    mock_edge = MagicMock()
    mock_edge.fact = "test fact"
    mock_edge.group_id = "AU"
    mock_edge.attributes = {"source_document_id": "doc1", "lifecycle_stage": "GL", "page_range": [1, 2]}
    
    mock_results.edges = [mock_edge]
    mock_results.edge_reranker_scores = [0.95]
    
    mock_graphiti.search_.return_value = mock_results
    
    results = await searcher.search("query", region="AU")
    
    assert len(results) == 1
    assert results[0].text == "test fact"
    assert results[0].region == "AU"
    assert results[0].source_document_id == "doc1"
    assert results[0].relevance_score == 0.95  # 0.95 * 0.5 + 0.95 * 0.5 = 0.95
    assert results[0].is_cross_region is False
    
    assert mock_graphiti.search_.call_count == 2
    # Both calls should use the target group_id
    _, kwargs1 = mock_graphiti.search_.call_args_list[0]
    _, kwargs2 = mock_graphiti.search_.call_args_list[1]
    assert kwargs1["group_ids"] == ["AU"]
    assert kwargs2["group_ids"] == ["AU"]

@pytest.mark.asyncio
async def test_search_fallback_cross_region(mock_graphiti, monkeypatch):
    class MockSettings:
        known_regions = ["AU", "MY", "UK", "IN"]
        
    # Patch get_settings where it's defined
    monkeypatch.setattr("knowledge_engine.config.get_settings", lambda: MockSettings())
    
    searcher = KnowledgeSearcher(mock_graphiti)
    
    empty_results = MagicMock()
    empty_results.edges = []
    empty_results.edge_reranker_scores = []
    
    fallback_results = MagicMock()
    mock_edge = MagicMock()
    mock_edge.fact = "cross region fact"
    mock_edge.group_id = "MY"
    mock_edge.attributes = {}
    fallback_results.edges = [mock_edge]
    fallback_results.edge_reranker_scores = [0.8]
    
    mock_graphiti.search_.side_effect = [
        empty_results, empty_results,      # First dual search (AU)
        fallback_results, fallback_results # Second dual search (All regions)
    ]
    
    results = await searcher.search("query", region="AU")
    
    assert len(results) == 1
    assert results[0].text == "cross region fact"
    assert results[0].region == "MY"
    assert results[0].is_cross_region is True
    assert results[0].relevance_score == 0.8
    
    assert mock_graphiti.search_.call_count == 4
    # First dual search with AU
    assert mock_graphiti.search_.call_args_list[0][1]["group_ids"] == ["AU"]
    assert mock_graphiti.search_.call_args_list[1][1]["group_ids"] == ["AU"]
    # Second dual search with all regions
    assert mock_graphiti.search_.call_args_list[2][1]["group_ids"] == ["AU", "MY", "UK", "IN"]
    assert mock_graphiti.search_.call_args_list[3][1]["group_ids"] == ["AU", "MY", "UK", "IN"]

@pytest.mark.asyncio
async def test_search_no_region_provided(mock_graphiti, monkeypatch):
    class MockSettings:
        known_regions = ["AU", "MY", "UK", "IN"]
        
    monkeypatch.setattr("knowledge_engine.config.get_settings", lambda: MockSettings())
    
    searcher = KnowledgeSearcher(mock_graphiti)
    
    mock_results = MagicMock()
    mock_edge = MagicMock()
    mock_edge.fact = "global fact"
    mock_edge.group_id = "UK"
    mock_edge.attributes = {}
    mock_results.edges = [mock_edge]
    mock_results.edge_reranker_scores = [0.9]
    
    mock_graphiti.search_.return_value = mock_results
    
    results = await searcher.search("query", region=None)
    
    assert len(results) == 1
    assert results[0].region == "UK"
    assert results[0].is_cross_region is False
    assert results[0].relevance_score == 0.9
    
    assert mock_graphiti.search_.call_count == 2
    _, kwargs = mock_graphiti.search_.call_args_list[0]
    assert kwargs["group_ids"] == ["AU", "MY", "UK", "IN"]

@pytest.mark.asyncio
async def test_search_alias_expansion(mock_graphiti, monkeypatch):
    class MockSettings:
        known_regions = ["AU"]

    monkeypatch.setattr("knowledge_engine.config.get_settings", lambda: MockSettings())

    # Mock AliasRegistry.load_from_yaml to return a dummy registry
    from knowledge_engine.graph.resolution import AliasRegistry
    mock_registry = AliasRegistry({"obstacle detection": "proximity_sensor_capability"})
    monkeypatch.setattr("knowledge_engine.graph.resolution.AliasRegistry.load_from_yaml", lambda *args, **kwargs: mock_registry)
    
    searcher = KnowledgeSearcher(mock_graphiti)
    
    mock_results = MagicMock()
    mock_edge = MagicMock()
    mock_edge.uuid = "123"
    mock_edge.fact = "test"
    mock_edge.group_id = "AU"
    mock_edge.attributes = {}
    mock_results.edges = [mock_edge]
    mock_results.edge_reranker_scores = [0.9]
    
    mock_graphiti.search_.return_value = mock_results
    
    await searcher.search("I need obstacle detection info", region="AU")
    
    assert mock_graphiti.search_.call_count == 2
    # Lexical call should be expanded
    lexical_call_kwargs = mock_graphiti.search_.call_args_list[0][1]
    assert lexical_call_kwargs["query"] == "I need obstacle detection info proximity_sensor_capability"
    
    # Semantic call should be unmodified
    semantic_call_kwargs = mock_graphiti.search_.call_args_list[1][1]
    assert semantic_call_kwargs["query"] == "I need obstacle detection info"

