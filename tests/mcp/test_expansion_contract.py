"""
Schema & contract tests for the 8 new enterprise RAG response models.
"""

from __future__ import annotations

from knowledge_engine.mcp.contract import (
    CommunityCluster,
    CompareDocumentsResponse,
    DeleteDocumentResponse,
    ExploreTopicsResponse,
    FactHistoryEntry,
    GetEntitySubgraphResponse,
    GetIngestionStatusResponse,
    IngestDocumentResponse,
    MultiQuerySearchResponse,
    TraceFactHistoryResponse,
)


def test_expansion_response_models_instantiation() -> None:
    ingest_resp = IngestDocumentResponse(source_document_id="test.pdf", episodes_created=3)
    assert ingest_resp.ok
    assert ingest_resp.source_document_id == "test.pdf"

    del_resp = DeleteDocumentResponse(
        source_document_id="test.pdf", episodes_deleted=3, deleted=True
    )
    assert del_resp.ok
    assert del_resp.deleted

    status_resp = GetIngestionStatusResponse(source_document_id="test.pdf", ingested=True)
    assert status_resp.ok
    assert status_resp.ingested

    subgraph_resp = GetEntitySubgraphResponse(center_entity_uuid="uuid-1", depth=2)
    assert subgraph_resp.ok
    assert subgraph_resp.depth == 2

    multi_resp = MultiQuerySearchResponse(original_query="query", expanded_queries=["var1", "var2"])
    assert multi_resp.ok
    assert len(multi_resp.expanded_queries) == 2

    compare_resp = CompareDocumentsResponse(doc_a_id="a.pdf", doc_b_id="b.pdf")
    assert compare_resp.ok
    assert compare_resp.doc_a_id == "a.pdf"

    comm = CommunityCluster(community_id="c1", name="Comm 1", summary="Sum 1", entity_count=5)
    topics_resp = ExploreTopicsResponse(communities=[comm])
    assert topics_resp.ok
    assert len(topics_resp.communities) == 1
    assert topics_resp.communities[0].entity_count == 5

    hist_entry = FactHistoryEntry(
        fact_uuid="f1", fact="Fact 1", relation_name="REL", temporal={"is_current": True}
    )
    hist_resp = TraceFactHistoryResponse(entity_uuid="uuid-1", history=[hist_entry])
    assert hist_resp.ok
    assert len(hist_resp.history) == 1
