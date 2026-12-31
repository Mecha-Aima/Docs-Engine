"""
Unit tests for the 8 new enterprise RAG tool handlers.
"""

from __future__ import annotations

from typing import Any

import pytest

from knowledge_engine.mcp import handlers
from knowledge_engine.mcp.contract import ErrorCode
from tests.mcp.conftest import (
    FakeEdge,
    FakeEpisode,
    FakeGraphiti,
    FakeNode,
    encode_provenance,
    make_provenance,
)


@pytest.mark.asyncio
async def test_ingest_document_invalid_args() -> None:
    client = FakeGraphiti()
    resp = await handlers.ingest_document(client, file_path="")
    assert not resp.ok
    assert resp.error is not None
    assert resp.error.code == ErrorCode.INVALID_ARGUMENT

    resp_not_found = await handlers.ingest_document(
        client, file_path="/tmp/non_existent_file_xyz.pdf"
    )
    assert not resp_not_found.ok
    assert resp_not_found.error is not None
    assert resp_not_found.error.code == ErrorCode.NOT_FOUND


@pytest.mark.asyncio
async def test_delete_document(monkeypatch: pytest.MonkeyPatch) -> None:
    ep = FakeEpisode(
        uuid="ep-doc1",
        group_id="MY",
        source_description=encode_provenance(make_provenance(filename="spec.pdf")),
    )
    client = FakeGraphiti(episodes=[ep])

    from graphiti_core.nodes import EpisodicNode

    async def fake_get_by_group_ids(driver: Any, group_ids: list[str], **kwargs: Any) -> list[Any]:
        return [ep]

    monkeypatch.setattr(EpisodicNode, "get_by_group_ids", fake_get_by_group_ids)

    resp = await handlers.delete_document(client, source_filename="spec.pdf", region="MY")
    assert resp.ok
    assert resp.deleted
    assert resp.episodes_deleted == 1
    assert "ep-doc1" in client.removed


@pytest.mark.asyncio
async def test_delete_document_invalid_args() -> None:
    client = FakeGraphiti()
    resp = await handlers.delete_document(client, source_filename="")
    assert not resp.ok
    assert resp.error is not None
    assert resp.error.code == ErrorCode.INVALID_ARGUMENT


@pytest.mark.asyncio
async def test_get_ingestion_status(monkeypatch: pytest.MonkeyPatch) -> None:
    ep = FakeEpisode(
        uuid="ep-doc1",
        group_id="MY",
        source_description=encode_provenance(make_provenance(filename="spec.pdf")),
    )
    client = FakeGraphiti(episodes=[ep])

    from graphiti_core.nodes import EpisodicNode

    async def fake_get_by_group_ids(driver: Any, group_ids: list[str], **kwargs: Any) -> list[Any]:
        return [ep]

    monkeypatch.setattr(EpisodicNode, "get_by_group_ids", fake_get_by_group_ids)

    resp = await handlers.get_ingestion_status(
        client, source_document_id="doc-my-gl", known_regions=["MY"]
    )
    assert resp.ok
    assert resp.ingested
    assert resp.episode_count == 1
    assert "MY" in resp.regions


@pytest.mark.asyncio
async def test_get_entity_subgraph(
    monkeypatch: pytest.MonkeyPatch, patch_episode_lookup: Any
) -> None:
    node_a = FakeNode(uuid="node-a", name="Capability A", group_id="MY")
    node_b = FakeNode(uuid="node-b", name="Capability B", group_id="MY")
    edge_ab = FakeEdge(
        uuid="edge-ab",
        source_node_uuid="node-a",
        target_node_uuid="node-b",
        fact="A relates to B",
        group_id="MY",
    )

    client = FakeGraphiti(nodes=[node_a, node_b], edges=[edge_ab])

    from graphiti_core.edges import EntityEdge
    from graphiti_core.nodes import EntityNode

    async def fake_get_by_uuid(driver: Any, uuid: str) -> Any:
        if uuid == "node-a":
            return node_a
        if uuid == "node-b":
            return node_b
        raise Exception("NodeNotFoundError")

    async def fake_get_by_node_uuid(driver: Any, uuid: str) -> list[Any]:
        if uuid in ("node-a", "node-b"):
            return [edge_ab]
        return []

    monkeypatch.setattr(EntityNode, "get_by_uuid", fake_get_by_uuid)
    monkeypatch.setattr(EntityEdge, "get_by_node_uuid", fake_get_by_node_uuid)

    resp = await handlers.get_entity_subgraph(
        client, uuid="node-a", depth=1, region="MY", known_regions=["MY"]
    )
    assert resp.ok
    assert resp.center_entity_uuid == "node-a"
    assert resp.center_entity is not None
    assert resp.center_entity.name == "Capability A"
    assert len(resp.connected_entities) == 1
    assert resp.connected_entities[0].uuid == "node-b"
    assert len(resp.edges) == 1


@pytest.mark.asyncio
async def test_multi_query_search(
    monkeypatch: pytest.MonkeyPatch, patch_episode_lookup: Any
) -> None:
    edge = FakeEdge(
        uuid="edge-1", fact="Sensor radar configured", group_id="MY", episodes=["ep-gl"]
    )
    client = FakeGraphiti(edges=[edge])
    patch_episode_lookup["ep-gl"] = FakeEpisode(
        uuid="ep-gl", group_id="MY", source_description=encode_provenance(make_provenance())
    )

    resp = await handlers.multi_query_search(client, query="sensor radar", known_regions=["MY"])
    assert resp.ok
    assert resp.original_query == "sensor radar"
    assert len(resp.expanded_queries) >= 2
    assert len(resp.results) == 1
    assert resp.results[0].uuid == "edge-1"


@pytest.mark.asyncio
async def test_compare_documents(
    monkeypatch: pytest.MonkeyPatch, patch_episode_lookup: Any
) -> None:
    prov_a = make_provenance(filename="doc_a.pdf")
    prov_a.source_document_id = "doc_a.pdf"
    prov_b = make_provenance(filename="doc_b.pdf")
    prov_b.source_document_id = "doc_b.pdf"

    patch_episode_lookup["ep-a"] = FakeEpisode(
        uuid="ep-a", group_id="MY", source_description=encode_provenance(prov_a)
    )
    patch_episode_lookup["ep-b"] = FakeEpisode(
        uuid="ep-b", group_id="MY", source_description=encode_provenance(prov_b)
    )

    edge_a = FakeEdge(
        uuid="e-a",
        fact="Param set to 10",
        source_node_uuid="n1",
        target_node_uuid="n2",
        name="CONFIG",
        episodes=["ep-a"],
    )
    edge_b = FakeEdge(
        uuid="e-b",
        fact="Param set to 20",
        source_node_uuid="n1",
        target_node_uuid="n2",
        name="CONFIG",
        episodes=["ep-b"],
    )

    client = FakeGraphiti(edges=[edge_a, edge_b])

    node_1 = FakeNode(uuid="n1", name="Sensor", group_id="MY")
    node_2 = FakeNode(uuid="n2", name="Limit", group_id="MY")

    from graphiti_core.nodes import EntityNode

    async def fake_get_by_uuid(driver: Any, uuid: str) -> Any:
        return node_1 if uuid == "n1" else node_2

    monkeypatch.setattr(EntityNode, "get_by_uuid", fake_get_by_uuid)

    resp = await handlers.compare_documents(
        client, doc_a_id="doc_a.pdf", doc_b_id="doc_b.pdf", known_regions=["MY"]
    )
    assert resp.ok
    assert resp.doc_a_id == "doc_a.pdf"
    assert resp.doc_b_id == "doc_b.pdf"
    assert len(resp.doc_a_facts) == 1
    assert len(resp.doc_b_facts) == 1
    assert len(resp.conflicting_facts) == 1


@pytest.mark.asyncio
async def test_explore_topics(monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeGraphiti()

    from graphiti_core.nodes import CommunityNode

    comm = FakeNode(
        uuid="comm-1", name="Safety Systems", summary="Cluster about sensors", group_id="MY"
    )
    comm.entity_uuids = ["node-a", "node-b"]

    async def fake_get_by_group_ids(driver: Any, group_ids: list[str]) -> list[Any]:
        return [comm]

    monkeypatch.setattr(CommunityNode, "get_by_group_ids", fake_get_by_group_ids)

    resp = await handlers.explore_topics(client, group_ids=["MY"], known_regions=["MY"])
    assert resp.ok
    assert len(resp.communities) == 1
    assert resp.communities[0].community_id == "comm-1"
    assert resp.communities[0].name == "Safety Systems"


@pytest.mark.asyncio
async def test_trace_fact_history(
    monkeypatch: pytest.MonkeyPatch, patch_episode_lookup: Any
) -> None:
    node = FakeNode(uuid="node-a", name="Safety Feature", group_id="MY")
    edge_hist = FakeEdge(
        uuid="edge-h1",
        fact="Feature active",
        name="STATUS",
        source_node_uuid="node-a",
        target_node_uuid="node-b",
        episodes=["ep-gl"],
        attributes={"disputed": True},
    )
    client = FakeGraphiti(nodes=[node], edges=[edge_hist])

    patch_episode_lookup["ep-gl"] = FakeEpisode(
        uuid="ep-gl", group_id="MY", source_description=encode_provenance(make_provenance())
    )

    from graphiti_core.edges import EntityEdge
    from graphiti_core.nodes import EntityNode

    async def fake_get_by_uuid(driver: Any, uuid: str) -> Any:
        return node

    async def fake_get_by_node_uuid(driver: Any, uuid: str) -> list[Any]:
        return [edge_hist]

    monkeypatch.setattr(EntityNode, "get_by_uuid", fake_get_by_uuid)
    monkeypatch.setattr(EntityEdge, "get_by_node_uuid", fake_get_by_node_uuid)

    resp = await handlers.trace_fact_history(
        client, entity_uuid="node-a", region="MY", known_regions=["MY"]
    )
    assert resp.ok
    assert resp.entity_uuid == "node-a"
    assert len(resp.history) == 1
    assert resp.history[0].disputed
