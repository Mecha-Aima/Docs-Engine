import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from knowledge_engine.ingestion.graphiti_pipeline import GraphitiIngestionPipeline

@pytest.mark.asyncio
async def test_submit_unit_async_success():
    # Mock an async Graphiti client
    mock_client = MagicMock()
    mock_client.add_episode = AsyncMock()

    pipeline = GraphitiIngestionPipeline(mock_client)
    
    content = "BLURB: This is a test content unit."
    region = "US"
    metadata = {"source_path": "data/intake/US/GL/doc1.txt", "lifecycle_stage": "GL"}

    success = await pipeline.submit_unit(content, region, metadata)

    assert success is True
    mock_client.add_episode.assert_awaited_once_with(
        episode=content,
        group_id=region,
        metadata=metadata
    )

@pytest.mark.asyncio
async def test_submit_unit_sync_success():
    # Mock a sync Graphiti client
    mock_client = MagicMock()
    mock_client.add_episode = MagicMock()

    pipeline = GraphitiIngestionPipeline(mock_client)
    
    content = "BLURB: This is a test content unit."
    region = "UK"
    metadata = {"source_path": "data/intake/UK/AGL/doc2.txt", "lifecycle_stage": "AGL"}

    success = await pipeline.submit_unit(content, region, metadata)

    assert success is True
    mock_client.add_episode.assert_called_once_with(
        episode=content,
        group_id=region,
        metadata=metadata
    )

@pytest.mark.asyncio
async def test_submit_unit_failure_logging():
    mock_client = MagicMock()
    mock_client.add_episode = AsyncMock(side_effect=Exception("API Timeout"))

    pipeline = GraphitiIngestionPipeline(mock_client)

    content = "BLURB: Content unit"
    region = "MY"
    metadata = {"source_path": "data/intake/MY/GL/doc3.txt"}

    with patch("knowledge_engine.ingestion.graphiti_pipeline.logger.error") as mock_log_error:
        success = await pipeline.submit_unit(content, region, metadata)
        assert success is False
        mock_log_error.assert_called_once()
        log_message = mock_log_error.call_args[0][0]
        assert "API Timeout" in log_message
        assert "MY" in log_message

@pytest.mark.asyncio
async def test_submit_batch():
    mock_client = MagicMock()
    # Mock client where one call succeeds, one fails
    async def mock_add_episode(episode, group_id, metadata):
        if group_id == "FAIL":
            raise Exception("Connectivity drop")
        return None

    mock_client.add_episode = AsyncMock(side_effect=mock_add_episode)

    pipeline = GraphitiIngestionPipeline(mock_client)

    batch_items = [
        {
            "content": "BLURB: Item 1",
            "region": "US",
            "metadata": {"source_path": "path1"}
        },
        {
            "content": "BLURB: Item 2",
            "region": "FAIL",
            "metadata": {"source_path": "path2"}
        }
    ]

    results = await pipeline.submit_batch(batch_items)

    assert len(results["success"]) == 1
    assert results["success"][0]["region"] == "US"
    assert len(results["failed"]) == 1
    assert results["failed"][0]["region"] == "FAIL"
