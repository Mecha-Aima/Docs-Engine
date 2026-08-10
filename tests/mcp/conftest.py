"""
Fakes for the MCP handler tests.

The handlers are written to take a Graphiti client rather than reach for a
global, so they can be exercised against these fakes with no database, no
LLM, and no MCP session. That is the whole reason `handlers.py` holds the
logic and `server.py` holds only transport.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pytest

from knowledge_engine.mcp.provenance import Provenance, encode_provenance

NOW = datetime(2025, 7, 22, tzinfo=UTC)
GL_DATE = datetime(2025, 3, 14, tzinfo=UTC)


def make_provenance(
    region: str = "MY",
    lifecycle_stage: str = "GL",
    filename: str = "MY_GoLive_Spec.pdf",
    section: str = "4. Sensors > 4.2 Thresholds",
) -> Provenance:
    return Provenance(
        source_document_id=f"doc-{region.lower()}-{lifecycle_stage.lower()}",
        source_filename=filename,
        region=region,
        lifecycle_stage=lifecycle_stage,
        section_path=section,
        page_start=18,
        page_end=18,
        content_type="table",
        document_date=GL_DATE if lifecycle_stage == "GL" else NOW,
    )


@dataclass
class FakeEpisode:
    uuid: str
    group_id: str
    source_description: str
    name: str = "episode"
    content: str = "chunk text"
    valid_at: datetime = GL_DATE
    created_at: datetime = GL_DATE
    entity_edges: list[str] = field(default_factory=list)
    source: Any = None


@dataclass
class FakeEdge:
    uuid: str
    fact: str
    name: str = "GOVERNED_BY"
    group_id: str = "MY"
    source_node_uuid: str = "node-a"
    target_node_uuid: str = "node-b"
    episodes: list[str] = field(default_factory=list)
    valid_at: datetime | None = GL_DATE
    invalid_at: datetime | None = None
    expired_at: datetime | None = None
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class FakeNode:
    uuid: str
    name: str
    group_id: str = "MY"
    summary: str = ""
    labels: list[str] = field(default_factory=lambda: ["Entity", "Capability"])
    attributes: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = GL_DATE


class FakeDriver:
    """Minimal driver stand-in. `provider` is left as a non-FalkorDB sentinel
    so `_driver_for_region` short-circuits and no cloning is attempted."""

    provider = "fake"
    _database = "test"


class FakeSearchResults:
    def __init__(self, edges: list[Any] | None = None, nodes: list[Any] | None = None) -> None:
        self.edges = edges or []
        self.nodes = nodes or []


class FakeGraphiti:
    """
    Records calls and replays canned results.

    `search_calls` is asserted on directly in the region-scoping tests: what
    matters there is the group_ids the handler *sends to Graphiti*, which is
    where the FalkorDB "None does not mean all regions" bug would reappear.
    """

    def __init__(
        self,
        edges: list[Any] | None = None,
        nodes: list[Any] | None = None,
        episodes: list[Any] | None = None,
        raises: Exception | None = None,
    ) -> None:
        self.driver = FakeDriver()
        self._edges = edges or []
        self._nodes = nodes or []
        self.episodes = {ep.uuid: ep for ep in (episodes or [])}
        self._raises = raises
        self.search_calls: list[dict[str, Any]] = []
        self.added: list[dict[str, Any]] = []
        self.removed: list[str] = []

    async def search_(self, **kwargs: Any) -> FakeSearchResults:
        if self._raises:
            raise self._raises
        self.search_calls.append(kwargs)
        return FakeSearchResults(edges=list(self._edges), nodes=list(self._nodes))

    async def add_episode(self, **kwargs: Any) -> Any:
        if self._raises:
            raise self._raises
        self.added.append(kwargs)

        episode = FakeEpisode(
            uuid="ep-new",
            group_id=kwargs["group_id"],
            source_description=kwargs["source_description"],
        )
        return type(
            "Result",
            (),
            {
                "episode": episode,
                "nodes": list(self._nodes),
                "edges": list(self._edges),
            },
        )()

    async def remove_episode(self, uuid: str) -> None:
        if self._raises:
            raise self._raises
        self.removed.append(uuid)


@pytest.fixture
def gl_edge() -> FakeEdge:
    """A GL fact that a later AGL document has superseded."""
    return FakeEdge(
        uuid="edge-gl",
        fact="The Lateral Obstacle Alert triggers at a distance of 1.8 m.",
        episodes=["ep-gl"],
        valid_at=GL_DATE,
        invalid_at=NOW,
        expired_at=NOW,
    )


@pytest.fixture
def agl_edge() -> FakeEdge:
    """The AGL fact that replaced it."""
    return FakeEdge(
        uuid="edge-agl",
        fact="The Lateral Obstacle Alert triggers at a distance of 2.5 m.",
        episodes=["ep-agl"],
        valid_at=NOW,
    )


@pytest.fixture
def episodes() -> list[FakeEpisode]:
    return [
        FakeEpisode(
            uuid="ep-gl",
            group_id="MY",
            source_description=encode_provenance(make_provenance(lifecycle_stage="GL")),
        ),
        FakeEpisode(
            uuid="ep-agl",
            group_id="MY",
            source_description=encode_provenance(
                make_provenance(
                    lifecycle_stage="AGL", filename="MY_AGL_Field_Update.pdf", section="2.1"
                )
            ),
            valid_at=NOW,
        ),
    ]


@pytest.fixture
def patch_episode_lookup(monkeypatch: pytest.MonkeyPatch) -> Any:
    """
    Redirect `EpisodicNode.get_by_uuids` / `get_by_entity_node_uuid` at the
    fake client's episode store. The handlers import EpisodicNode lazily
    inside functions, so patching the class attribute is what reaches them.
    """
    from graphiti_core.nodes import EpisodicNode

    store: dict[str, Any] = {}

    async def fake_get_by_uuids(driver: Any, uuids: list[str], **_: Any) -> list[Any]:
        return [store[u] for u in uuids if u in store]

    async def fake_get_by_entity_node_uuid(driver: Any, entity_node_uuid: str) -> list[Any]:
        return list(store.values())

    monkeypatch.setattr(EpisodicNode, "get_by_uuids", fake_get_by_uuids)
    monkeypatch.setattr(EpisodicNode, "get_by_entity_node_uuid", fake_get_by_entity_node_uuid)
    return store
