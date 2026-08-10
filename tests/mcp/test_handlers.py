"""
Tests for the MCP query handlers (mcp/handlers.py).

Focus is on the behaviour the contract promises and that the Phase 0 spike
found to be easy to get wrong:
  - every returned fact carries decoded provenance
  - superseded facts are hidden by default and retrievable on request
  - an omitted region filter expands to every known region, never None
  - failures come back as typed errors rather than exceptions
"""

from __future__ import annotations

import pytest

from knowledge_engine.mcp import handlers
from knowledge_engine.mcp.contract import ErrorCode
from knowledge_engine.mcp.provenance import Provenance
from tests.mcp.conftest import FakeGraphiti, FakeNode

REGIONS = ["MY", "AU", "UK"]


# ---------------------------------------------------------------------------
# Argument handling
# ---------------------------------------------------------------------------


def test_limit_is_clamped_not_rejected() -> None:
    # An agent asking for 500 wants "as many as you can"; failing teaches it nothing.
    assert handlers.normalise_limit(500) == handlers.MAX_LIMIT
    assert handlers.normalise_limit(None) == handlers.DEFAULT_LIMIT
    assert handlers.normalise_limit(3) == 3


def test_zero_or_negative_limit_is_an_error() -> None:
    with pytest.raises(handlers.InvalidArgument):
        handlers.normalise_limit(0)


def test_unknown_region_is_rejected() -> None:
    with pytest.raises(handlers.InvalidArgument, match="ZZ"):
        handlers.normalise_group_ids(["ZZ"], REGIONS)


def test_omitted_region_expands_to_all_known_regions() -> None:
    # The FalkorDB trap: passing None through would search one arbitrary graph.
    assert handlers.resolve_search_scope(None, REGIONS) == REGIONS
    assert handlers.resolve_search_scope([], REGIONS) == REGIONS


def test_no_regions_configured_and_none_requested_is_an_error() -> None:
    with pytest.raises(handlers.InvalidArgument, match="KNOWN_REGIONS"):
        handlers.resolve_search_scope(None, [])


# ---------------------------------------------------------------------------
# Error classification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("exc", "expected", "retryable"),
    [
        (handlers.InvalidArgument("bad"), ErrorCode.INVALID_ARGUMENT, False),
        (ConnectionError("Connection closed by server"), ErrorCode.BACKEND_UNAVAILABLE, True),
        (RuntimeError("RateLimitError: slow down"), ErrorCode.UPSTREAM_MODEL_ERROR, True),
        (ZeroDivisionError("nope"), ErrorCode.INTERNAL_ERROR, False),
    ],
)
def test_exceptions_map_onto_the_taxonomy(
    exc: Exception, expected: ErrorCode, retryable: bool
) -> None:
    error = handlers.classify_exception(exc)
    assert error.code is expected
    assert error.retryable is retryable


def test_error_detail_never_leaks_a_traceback() -> None:
    error = handlers.classify_exception(ZeroDivisionError("division by zero"))
    assert "Traceback" not in (error.detail or "")
    assert 'File "' not in (error.detail or "")


# ---------------------------------------------------------------------------
# search_facts
# ---------------------------------------------------------------------------


async def test_search_facts_attaches_decoded_provenance(
    agl_edge, episodes, patch_episode_lookup
) -> None:
    patch_episode_lookup.update({ep.uuid: ep for ep in episodes})
    graphiti = FakeGraphiti(edges=[agl_edge])

    response = await handlers.search_facts(graphiti, "threshold", known_regions=REGIONS)

    assert response.ok
    (fact,) = response.results
    (provenance,) = fact.provenance
    assert provenance.available
    assert provenance.region == "MY"
    assert provenance.record is not None
    assert provenance.record.lifecycle_stage == "AGL"
    assert "MY_AGL_Field_Update.pdf" in (provenance.citation or "")


async def test_superseded_facts_are_hidden_by_default(
    gl_edge, agl_edge, episodes, patch_episode_lookup
) -> None:
    patch_episode_lookup.update({ep.uuid: ep for ep in episodes})
    graphiti = FakeGraphiti(edges=[gl_edge, agl_edge])

    response = await handlers.search_facts(graphiti, "threshold", known_regions=REGIONS)

    assert [f.uuid for f in response.results] == ["edge-agl"]
    assert response.results[0].temporal.is_current


async def test_superseded_facts_are_retrievable_as_history(
    gl_edge, agl_edge, episodes, patch_episode_lookup
) -> None:
    patch_episode_lookup.update({ep.uuid: ep for ep in episodes})
    graphiti = FakeGraphiti(edges=[gl_edge, agl_edge])

    response = await handlers.search_facts(
        graphiti, "threshold", include_superseded=True, known_regions=REGIONS
    )

    by_uuid = {f.uuid: f for f in response.results}
    assert set(by_uuid) == {"edge-gl", "edge-agl"}
    # Closed, not deleted — the history is still there with its window.
    assert by_uuid["edge-gl"].temporal.is_current is False
    assert by_uuid["edge-gl"].temporal.invalid_at is not None


async def test_search_never_passes_none_group_ids_to_graphiti(agl_edge) -> None:
    graphiti = FakeGraphiti(edges=[agl_edge])

    await handlers.search_facts(graphiti, "anything", known_regions=REGIONS)

    assert graphiti.search_calls[0]["group_ids"] == REGIONS


async def test_search_does_not_mutate_the_shared_recipe(agl_edge) -> None:
    # The recipes are module-level singletons; setting .limit in place would
    # leak the limit into every other caller in the process.
    from graphiti_core.search.search_config_recipes import EDGE_HYBRID_SEARCH_RRF

    original = EDGE_HYBRID_SEARCH_RRF.limit
    graphiti = FakeGraphiti(edges=[agl_edge])

    await handlers.search_facts(graphiti, "anything", limit=3, known_regions=REGIONS)

    assert EDGE_HYBRID_SEARCH_RRF.limit == original
    assert graphiti.search_calls[0]["config"].limit == 3


async def test_empty_query_is_an_invalid_argument() -> None:
    response = await handlers.search_facts(FakeGraphiti(), "   ", known_regions=REGIONS)
    assert response.error is not None
    assert response.error.code is ErrorCode.INVALID_ARGUMENT


async def test_no_matches_is_success_not_an_error() -> None:
    # "Not documented in your region" is a real answer, not a failure.
    response = await handlers.search_facts(FakeGraphiti(edges=[]), "x", known_regions=REGIONS)
    assert response.ok
    assert response.results == []


async def test_backend_failure_becomes_a_retryable_error() -> None:
    graphiti = FakeGraphiti(raises=ConnectionError("Connection closed by server"))
    response = await handlers.search_facts(graphiti, "x", known_regions=REGIONS)

    assert response.error is not None
    assert response.error.code is ErrorCode.BACKEND_UNAVAILABLE
    assert response.error.retryable


async def test_missing_source_episode_is_reported_not_dropped(agl_edge) -> None:
    # An edge referencing a deleted episode must still say where it thinks it
    # came from; silently returning no provenance would look like a clean fact.
    graphiti = FakeGraphiti(edges=[agl_edge])

    response = await handlers.search_facts(graphiti, "x", known_regions=REGIONS)

    (provenance,) = response.results[0].provenance
    assert provenance.available is False
    assert provenance.episode_uuid == "ep-agl"


async def test_unparseable_source_description_degrades_visibly(
    agl_edge, patch_episode_lookup
) -> None:
    from tests.mcp.conftest import FakeEpisode

    patch_episode_lookup["ep-agl"] = FakeEpisode(
        uuid="ep-agl", group_id="MY", source_description="written by hand"
    )
    graphiti = FakeGraphiti(edges=[agl_edge])

    response = await handlers.search_facts(graphiti, "x", known_regions=REGIONS)

    (provenance,) = response.results[0].provenance
    assert provenance.available is False
    assert provenance.raw_source_description == "written by hand"


# ---------------------------------------------------------------------------
# search_entities / list_episodes / add_episode
# ---------------------------------------------------------------------------


async def test_search_entities_returns_typed_entities_with_provenance(
    episodes, patch_episode_lookup
) -> None:
    patch_episode_lookup.update({episodes[0].uuid: episodes[0]})
    node = FakeNode(uuid="node-1", name="Lateral Obstacle Alert")
    graphiti = FakeGraphiti(nodes=[node])

    response = await handlers.search_entities(graphiti, "alert", known_regions=REGIONS)

    (entity,) = response.results
    assert entity.name == "Lateral Obstacle Alert"
    assert "Capability" in entity.labels
    assert entity.provenance[0].available


async def test_list_episodes_limit_applies_per_region(monkeypatch, episodes) -> None:
    from graphiti_core.nodes import EpisodicNode

    seen: list[list[str]] = []

    async def fake_get_by_group_ids(driver, group_ids, limit=None, **_):
        seen.append(list(group_ids))
        return episodes[:1]

    monkeypatch.setattr(EpisodicNode, "get_by_group_ids", fake_get_by_group_ids)

    response = await handlers.list_episodes(FakeGraphiti(), limit=1, known_regions=REGIONS)

    assert seen == [["MY"], ["AU"], ["UK"]]
    assert len(response.results) == 3


async def test_add_episode_encodes_provenance_and_uses_region_as_group_id() -> None:
    graphiti = FakeGraphiti(nodes=[FakeNode(uuid="n1", name="X")], edges=[])
    provenance = Provenance(
        source_document_id="d1",
        source_filename="f.pdf",
        region="AU",
        lifecycle_stage="AGL",
    )

    response = await handlers.add_episode(graphiti, "some content", provenance)

    assert response.ok
    call = graphiti.added[0]
    assert call["group_id"] == "AU"
    # source_description must be the encoded record, never free text — this is
    # what makes an unattributable fact impossible to create through this path.
    from knowledge_engine.mcp.provenance import decode_provenance

    assert decode_provenance(call["source_description"]) == provenance


async def test_add_episode_rejects_empty_content() -> None:
    provenance = Provenance(
        source_document_id="d1", source_filename="f.pdf", region="AU", lifecycle_stage="GL"
    )
    response = await handlers.add_episode(FakeGraphiti(), "  ", provenance)
    assert response.error is not None
    assert response.error.code is ErrorCode.INVALID_ARGUMENT


async def test_delete_episode_reports_success() -> None:
    graphiti = FakeGraphiti()
    response = await handlers.delete_episode(graphiti, "ep-1")
    assert response.deleted
    assert graphiti.removed == ["ep-1"]


async def test_graph_status_reports_disconnected_backend() -> None:
    graphiti = FakeGraphiti()

    class Boom:
        provider = property(lambda self: (_ for _ in ()).throw(ConnectionError("redis is down")))

    graphiti.driver = Boom()
    response = await handlers.graph_status(graphiti, known_regions=REGIONS)

    assert response.connected is False
    assert response.error is not None
    assert response.error.code is ErrorCode.BACKEND_UNAVAILABLE
