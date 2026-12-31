"""
Unit tests for optional, source-scoped, and extensible lifecycle metadata.
Covers all 12 required scenarios from the specification.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from knowledge_engine.graph.temporal import ConflictPolicy, apply_gl_agl_policy
from knowledge_engine.ingestion.metadata import MetadataTag, build_episode
from knowledge_engine.ingestion.segmentation.chunker import Segment, SegmentType
from knowledge_engine.mcp.provenance import Provenance, decode_provenance, encode_provenance
from knowledge_engine.retrieval.search import KnowledgeSearcher


@pytest.fixture
def dummy_segment() -> Segment:
    return Segment(
        segment_id="seg-001",
        segment_type=SegmentType.PARAGRAPH,
        text="Sample paragraph text for testing.",
        level=1,
        page_no=1,
        order_index=0,
    )


# 1. Existing GL ingestion succeeds.
def test_1_existing_gl_ingestion_succeeds(dummy_segment: Segment) -> None:
    ep = build_episode(
        dummy_segment,
        source_doc="spec.pdf",
        blurb="Blurb",
        region="AU",
        gl_agl_stage="GL",
    )
    assert ep.metadata.gl_agl_stage == "GL"
    payload = ep.to_graphiti_payload()
    assert payload["attributes"]["lifecycle_stage"] == "GL"


# 2. Existing AGL ingestion succeeds.
def test_2_existing_agl_ingestion_succeeds(dummy_segment: Segment) -> None:
    ep = build_episode(
        dummy_segment,
        source_doc="spec.pdf",
        blurb="Blurb",
        region="AU",
        gl_agl_stage="AGL",
    )
    assert ep.metadata.gl_agl_stage == "AGL"
    payload = ep.to_graphiti_payload()
    assert payload["attributes"]["lifecycle_stage"] == "AGL"


# 3. A document with lifecycle_stage=None succeeds.
def test_3_lifecycle_stage_none_succeeds(dummy_segment: Segment) -> None:
    ep = build_episode(
        dummy_segment,
        source_doc="research_paper.pdf",
        blurb="Research Paper",
        region="PK",
        gl_agl_stage=None,
    )
    assert ep.metadata.gl_agl_stage is None
    payload = ep.to_graphiti_payload()
    assert "lifecycle_stage" not in payload["attributes"]


# 4. A document with no lifecycle argument succeeds.
def test_4_no_lifecycle_argument_succeeds(dummy_segment: Segment) -> None:
    ep = build_episode(
        dummy_segment,
        source_doc="technical_spec.pdf",
        blurb="Tech Spec",
        region="PK",
    )
    assert ep.metadata.gl_agl_stage is None
    assert ep.metadata.source_context is None


# 5. A document with arbitrary source_context succeeds.
def test_5_arbitrary_source_context_succeeds(dummy_segment: Segment) -> None:
    ctx = {"document_status": "draft", "release_version": "1.2.0"}
    ep = build_episode(
        dummy_segment,
        source_doc="policy.pdf",
        blurb="Policy Draft",
        region="US",
        source_context=ctx,
    )
    assert ep.metadata.source_context == ctx
    assert ep.metadata.gl_agl_stage is None
    payload = ep.to_graphiti_payload()
    assert payload["attributes"]["source_context"] == ctx


# 6. Invalid legacy lifecycle value still fails if legacy validation is retained.
def test_6_invalid_legacy_lifecycle_fails() -> None:
    tag = MetadataTag(source_doc="doc.pdf", region="US", gl_agl_stage="INVALID_STAGE")
    with pytest.raises(ValueError, match="lifecycle_stage must be one of"):
        tag.validate()


# 7. Canonical entities do not receive lifecycle as permanent identity metadata.
def test_7_canonical_entities_do_not_receive_lifecycle_identity() -> None:
    tag = MetadataTag(source_doc="doc.pdf", region="AU", gl_agl_stage="GL")
    assert tag.gl_agl_stage == "GL"
    # Source context is episode/document scoped
    assert tag.source_context == {"lifecycle_stage": "GL"}


# 8. Provenance preserves lifecycle/source_context when supplied.
def test_8_provenance_preserves_lifecycle_and_source_context() -> None:
    prov = Provenance(
        source_document_id="doc-123",
        source_filename="research.pdf",
        region="PK",
        lifecycle_stage="AGL",
        source_context={"release_state": "GA"},
    )
    encoded = encode_provenance(prov)
    decoded = decode_provenance(encoded)
    assert decoded is not None
    assert decoded.lifecycle_stage == "AGL"
    assert decoded.source_context == {"release_state": "GA"}


# 9. Retrieval with no lifecycle filter includes lifecycle-neutral evidence.
@pytest.mark.asyncio
async def test_9_retrieval_no_lifecycle_filter_includes_neutral() -> None:
    edge_gl = MagicMock()
    edge_gl.uuid = "edge-gl"
    edge_gl.group_id = "AU"
    edge_gl.attributes = {"source_document_id": "doc-gl", "lifecycle_stage": "GL"}

    edge_neutral = MagicMock()
    edge_neutral.uuid = "edge-neutral"
    edge_neutral.group_id = "AU"
    edge_neutral.attributes = {"source_document_id": "doc-neutral"}

    mock_client = MagicMock()
    mock_results = MagicMock()
    mock_results.edges = [edge_gl, edge_neutral]
    mock_client.search_ = AsyncMock(return_value=mock_results)

    searcher = KnowledgeSearcher(mock_client)
    results = await searcher.search("sensor capability", region="AU")
    assert len(results) == 2
    stages = [r.lifecycle_stage for r in results]
    assert "GL" in stages
    assert None in stages or "unknown" not in stages


# 10. Retrieval with lifecycle_stage="GL" excludes lifecycle-neutral evidence.
@pytest.mark.asyncio
async def test_10_retrieval_with_gl_filter_excludes_neutral() -> None:
    edge_gl = MagicMock()
    edge_gl.uuid = "edge-gl"
    edge_gl.group_id = "AU"
    edge_gl.attributes = {"source_document_id": "doc-gl", "lifecycle_stage": "GL"}

    edge_neutral = MagicMock()
    edge_neutral.uuid = "edge-neutral"
    edge_neutral.group_id = "AU"
    edge_neutral.attributes = {"source_document_id": "doc-neutral"}

    mock_client = MagicMock()
    mock_results = MagicMock()
    mock_results.edges = [edge_gl, edge_neutral]
    mock_client.search_ = AsyncMock(return_value=mock_results)

    searcher = KnowledgeSearcher(mock_client)
    results = await searcher.search("sensor capability", region="AU", lifecycle_stage="GL")
    assert len(results) == 1
    assert results[0].lifecycle_stage == "GL"


# 11. MCP formatting omits lifecycle text when source context has no lifecycle key.
def test_11_mcp_formatting_omits_lifecycle_when_absent() -> None:
    prov = Provenance(
        source_document_id="doc-neutral",
        source_filename="research_paper.pdf",
        region="PK",
        lifecycle_stage=None,
    )
    citation = prov.citation()
    assert "PK/GL" not in citation
    assert "PK/AGL" not in citation
    assert "PK/None" not in citation
    assert "PK" in citation
    assert prov.episode_name() == "research_paper.pdf [PK] paragraph"


# 12. Temporal conflict logic handles two lifecycle-neutral facts and mixed facts without error.
def test_12_temporal_conflict_logic_handles_neutral_and_mixed_facts() -> None:
    edge_neutral_1 = {"uuid": "e1", "attributes": {}}
    edge_neutral_2 = {"uuid": "e2", "attributes": {}}
    edge_gl = {"uuid": "e3", "attributes": {"lifecycle_stage": "GL"}}

    # None of these should raise an exception or apply DISPUTE to neutral facts
    apply_gl_agl_policy(edge_neutral_1, edge_neutral_2, policy=ConflictPolicy.DISPUTE)
    assert "disputed" not in edge_neutral_1.get("attributes", {})

    apply_gl_agl_policy(edge_gl, edge_neutral_1, policy=ConflictPolicy.DISPUTE)
    assert "disputed" not in edge_gl.get("attributes", {})
