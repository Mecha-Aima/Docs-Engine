"""
Unit and Integration tests for top-level ingestion orchestrator (DOC-11, DOC-12).
"""

import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from knowledge_engine.ingestion.pipeline import add_document, add_corpus, _is_already_ingested


@pytest.mark.asyncio
async def test_add_document_heuristic(tmp_path):
    # Create a small markdown test file
    test_file = tmp_path / "test_spec_AU_GL.md"
    test_file.write_text("# Feature Specification\n\nThe obstacle detection capability supports side approach warnings.")

    mock_client = MagicMock()
    mock_client.add_episode = AsyncMock()

    # Call add_document with use_llm_blurbs=False (fast, free heuristic mode)
    episodes = await add_document(
        file_path=test_file,
        region="AU",
        lifecycle_stage="GL",
        graphiti_client=mock_client,
        use_llm_blurbs=False,
        force=True,
    )

    assert len(episodes) > 0
    ep = episodes[0]
    assert ep.metadata.region == "AU"
    assert ep.metadata.gl_agl_stage == "GL"
    assert ep.metadata.source_doc == "test_spec_AU_GL.md"
    
    payload = ep.to_graphiti_payload()
    assert payload["group_id"] == "AU"
    assert payload["attributes"]["region"] == "AU"
    assert payload["attributes"]["lifecycle_stage"] == "GL"


@pytest.mark.asyncio
async def test_add_document_idempotency(tmp_path):
    test_file = tmp_path / "test_idempotency.md"
    test_file.write_text("# Test Title\n\nContent for idempotency test.")

    mock_client = MagicMock()
    mock_client.add_episode = AsyncMock()

    # First call should generate episodes
    episodes1 = await add_document(
        file_path=test_file,
        graphiti_client=mock_client,
        use_llm_blurbs=False,
        force=False,
    )
    assert len(episodes1) > 0

    # Second call without force should return empty list due to idempotency guard
    episodes2 = await add_document(
        file_path=test_file,
        graphiti_client=mock_client,
        use_llm_blurbs=False,
        force=False,
    )
    assert len(episodes2) == 0


@pytest.mark.asyncio
async def test_add_document_submits_to_graphiti_mock(tmp_path):
    test_file = tmp_path / "test_mock.md"
    # Body text must clear should_skip_extraction's thresholds (min_chars=50,
    # min_words=8) or the paragraph segment is intentionally excluded from
    # graph submission -- same filter that skips headings/furniture in
    # production, not something this test should route around.
    test_file.write_text(
        "# Mock Document\n\n"
        "This paragraph exists specifically to test graphiti mock submission "
        "and is long enough to clear the extraction thresholds."
    )

    mock_client = MagicMock()
    mock_client.add_episode = AsyncMock()

    episodes = await add_document(
        file_path=test_file,
        region="UK",
        lifecycle_stage="AGL",
        graphiti_client=mock_client,
        use_llm_blurbs=False,
        force=True,
    )

    assert len(episodes) > 0
    graph_episode_count = sum(1 for ep in episodes if ep.segment_type != "heading")
    assert mock_client.add_episode.call_count == graph_episode_count
    
    call_kwargs = mock_client.add_episode.call_args.kwargs
    assert call_kwargs["group_id"] == "UK"
    assert "entity_types" in call_kwargs
    assert "edge_types" in call_kwargs
    assert "edge_type_map" in call_kwargs


@pytest.mark.asyncio
async def test_add_corpus(tmp_path):
    # Create multiple files in subfolders
    au_dir = tmp_path / "AU" / "GL"
    au_dir.mkdir(parents=True)
    f1 = au_dir / "sensor_spec.md"
    f1.write_text("# Sensor Spec\n\nSensor details for AU market.")

    uk_dir = tmp_path / "UK" / "AGL"
    uk_dir.mkdir(parents=True)
    f2 = uk_dir / "camera_update.md"
    f2.write_text("# Camera Update\n\nCamera update for UK market.")

    summary = await add_corpus(
        intake_dir=tmp_path,
        use_llm_blurbs=False,
        concurrency_limit=2,
    )

    assert summary["total_documents"] == 2
    assert summary["successful_documents"] == 2
    assert summary["failed_documents"] == 0
    assert summary["total_episodes"] >= 2
