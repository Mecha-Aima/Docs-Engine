import logging
import asyncio
from typing import Any, Dict, List, Union

logger = logging.getLogger(__name__)

class GraphitiIngestionPipeline:
    """
    Pipeline responsible for dispatching ingested and processed text units to Graphiti.
    """
    def __init__(self, client: Any):
        """
        Initializes the pipeline with a Graphiti client instance.
        """
        self.client = client

    async def submit_unit(self, content: str, region: str, metadata: dict) -> bool:
        """
        Submits a single content unit to Graphiti.
        
        Maps:
          - content -> episode
          - region -> group_id
          - metadata -> metadata / properties (we pass both to ensure compatibility)
        """
        if not content:
            logger.error("Failed submission: Content is empty.")
            return False

        try:
            # Check if add_episode is coroutine
            if asyncio.iscoroutinefunction(self.client.add_episode):
                await self.client.add_episode(
                    episode=content,
                    group_id=region,
                    metadata=metadata
                )
            else:
                self.client.add_episode(
                    episode=content,
                    group_id=region,
                    metadata=metadata
                )
            logger.info(f"Successfully submitted unit for region {region} to Graphiti.")
            return True
        except Exception as e:
            logger.error(
                f"Failed to submit unit to Graphiti (Region: {region}, "
                f"Source: {metadata.get('source_path', 'unknown')}). Error: {str(e)}"
            )
            return False

    async def submit_batch(self, items: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        """
        Submits a batch of content units to Graphiti.
        Ensures failures do not crash the entire batch process.
        """
        results = {
            "success": [],
            "failed": []
        }

        for item in items:
            content = item.get("content", "")
            region = item.get("region", "")
            metadata = item.get("metadata", {})

            success = await self.submit_unit(content, region, metadata)
            if success:
                results["success"].append(item)
            else:
                results["failed"].append(item)

        return results
