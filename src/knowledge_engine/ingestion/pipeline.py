"""
ingestion/pipeline.py  —  DOC-11, DOC-12
==========================================
The top-level ingestion orchestrator: wires parsing → segmentation →
blurb generation → metadata tagging → Graphiti episode submission into
one callable entry point.

The public API is a single function: add_episode(). Everything else in
this folder is implementation detail that pipeline.py composes.

Owner: teammate assigned to DOC-11 and DOC-12.
Epic:  Ingestion (DOC-7 through DOC-13)

What belongs here
-----------------
- add_episode(file_path, region, lifecycle_stage, graphiti_client)
    orchestrates all ingestion steps for one document and submits every
    resulting segment as a Graphiti episode
- Idempotency guard: check whether a source_document_id has already been
  ingested (query Graphiti's episode store by source ID); skip or update
  rather than duplicating (DOC-12)
- Async / batch support: all LLM calls (blurbs) and Graphiti add_episode()
  calls should be awaitable; use asyncio.gather() where steps are independent
  across segments
- Error handling: a parsing failure on one document must not abort the
  entire batch run; log and continue; emit structured failure records
- Progress logging: emit structured log lines (JSON) so an operator can
  tail ingestion without reading Python tracebacks

What does NOT belong here
--------------------------
- Any Docling API surface   → parsing/
- Any chunking decisions    → segmentation/
- Blurb prompt engineering  → blurbs/
- Metadata field logic      → metadata.py
- Graph schema decisions    → graph/

Graphiti add_episode() signature reference
------------------------------------------
    await graphiti.add_episode(
        name=str,               # human-readable episode label
        episode_body=str,       # blurb + segment text concatenated
        source=EpisodeType.text,
        source_description=str, # short description shown in graph UI
        group_id=str,           # ← encode REGION here (e.g. "AU", "MY")
        reference_time=datetime,
        entity_types=dict,      # ← pass your EntityConfig from graph/schema/
        # Additional metadata goes into episode properties; check Graphiti
        # docs for the correct kwarg name in your installed version.
    )

Key references
--------------
- Graphiti add_episode docs: https://help.getzep.com/graphiti
- Implementation plan §4, §8.2
- DOC-11, DOC-12 acceptance criteria
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# TODO (DOC-11): Implement add_document()  ← top-level entry point
# ---------------------------------------------------------------------------
# This function should be importable by any CLI, scheduler, or test:
#
#   from knowledge_engine.ingestion.pipeline import add_document
#   await add_document(path=Path("specs/AU_GL_sensor.pdf"),
#                      region="AU",
#                      lifecycle_stage="GL",
#                      graphiti_client=client)
#
# Internally it should call, in order:
#   1. parsing.parse_document(path)         → DoclingResult
#   2. segmentation.segment(result)         → list[Segment]
#   3. blurbs.generate_blurbs(segments)     → list[BlurbedSegment]
#   4. metadata.build_metadata_tag(...)     → MetadataTag per segment
#   5. graphiti_client.add_episode(...)     for each BlurbedSegment
# ---------------------------------------------------------------------------


async def add_document(
    file_path: Path,
    region: str,
    lifecycle_stage: str,
    # TODO (DOC-11): add graphiti_client: Graphiti parameter once
    # config.py's get_graphiti_client() is stable
) -> None:
    """
    Full ingestion pipeline for a single document.

    Parses, segments, generates blurbs, tags metadata, and submits
    all resulting episodes to Graphiti.
    """
    # TODO (DOC-11): implement
    raise NotImplementedError


import logging
logger = logging.getLogger(__name__)

async def check_document_idempotency(
    graphiti_client, 
    group_id: str,
    source_path: str, 
    current_file_hash: str
) -> bool:
    """
    DOC-12: Idempotency Check
    Checks whether a document has already been fully ingested into the graph DB.
    - If the file hash matches perfectly, return True (skip ingestion silently).
    - If the file hash differs, invalidates/deletes old episodes and returns False (re-ingest).
    """
    try:
        # Query existing episodes stored under this specific region 
        try:
            region_episodes = await graphiti_client.get_episodes(group_id=group_id)
        except AttributeError:
            # Fallback if specific graphiti-client version uses different namespace
            region_episodes = await graphiti_client.get_episodes_by_group_id(group_id=group_id)
            
        # Isolate episodes belonging exclusively to our target file
        doc_episodes = [ep for ep in region_episodes if getattr(ep, 'source', None) == source_path]
        
        if not doc_episodes:
            return False  # Never ingested before
            
        # Check integrity of the existing file_hash 
        # (It natively sits natively inside the Graphiti element properties payload)
        old_hash = getattr(doc_episodes[0], 'file_hash', None)
        
        if old_hash == current_file_hash:
            logger.info(f"[Idempotency Guard] '{source_path}' already ingested perfectly. Skipping.")
            return True
            
        logger.warning(f"[Idempotency Update] '{source_path}' hash differs! Purging {len(doc_episodes)} outdated episodes.")
        
        # Purge the outdated Graphiti nodes to ensure the new payload overwrites it cleanly
        for legacy_ep in doc_episodes:
            await graphiti_client.delete_episode(legacy_ep.name)
            
        return False

    except Exception as e:
        logger.error(f"[Idempotency Exception] Connection check failed for '{source_path}': {e}. Defaulting to re-ingestion.")
        return False
