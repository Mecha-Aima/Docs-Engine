"""
ingestion/pipeline.py  —  DOC-11, DOC-12
==========================================
The top-level ingestion orchestrator: wires parsing → segmentation →
blurb generation → metadata tagging → Graphiti episode submission into
one callable entry point.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from knowledge_engine.config import get_graphiti_client, get_settings
from knowledge_engine.graph.schema import (
    get_edge_type_map,
    get_edge_types,
    get_entity_types,
)
from knowledge_engine.ingestion.blurbs.blurb_generator import (
    BlurbGenerator,
    generate_blurbs_for_document,
)
from knowledge_engine.ingestion.manifest import (
    calculate_sha256,
    infer_metadata_from_path,
    scan_and_generate_manifest,
)
from knowledge_engine.ingestion.metadata import Episode, build_episodes
from knowledge_engine.ingestion.parsing.parser import DoclingParser
from knowledge_engine.ingestion.segmentation.chunker import LayoutSegmenter, should_skip_extraction

logger = logging.getLogger(__name__)

# Cache of ingested document SHA256 hashes to prevent redundant processing (DOC-12)
_INGESTED_HASH_CACHE: set[str] = set()

# Cache schema lookups (DOC-OPT-INGEST)
_ENTITY_TYPES_CACHE = None
_EDGE_TYPES_CACHE = None
_EDGE_TYPE_MAP_CACHE = None

def _get_cached_entity_types():
    global _ENTITY_TYPES_CACHE
    if _ENTITY_TYPES_CACHE is None:
        _ENTITY_TYPES_CACHE = get_entity_types()
    return _ENTITY_TYPES_CACHE

def _get_cached_edge_types():
    global _EDGE_TYPES_CACHE
    if _EDGE_TYPES_CACHE is None:
        _EDGE_TYPES_CACHE = get_edge_types()
    return _EDGE_TYPES_CACHE

def _get_cached_edge_type_map():
    global _EDGE_TYPE_MAP_CACHE
    if _EDGE_TYPE_MAP_CACHE is None:
        _EDGE_TYPE_MAP_CACHE = get_edge_type_map()
    return _EDGE_TYPE_MAP_CACHE


def _get_episode_type() -> Any:
    """Helper to safely import EpisodeType from graphiti_core."""
    try:
        from graphiti_core.nodes import EpisodeType
        return EpisodeType.text
    except Exception:
        return "text"


async def _is_already_ingested(
    source_document_id: str,
    file_hash: str,
    graphiti_client: Any = None,
    force: bool = False,
) -> bool:
    """
    Check whether a document (by ID or SHA256 hash) has already been ingested. (DOC-12)
    """
    if force:
        return False

    if file_hash in _INGESTED_HASH_CACHE:
        logger.info(f"[Idempotency] Document '{source_document_id}' (hash: {file_hash[:8]}...) already ingested in session cache. Skipping.")
        return True

    if graphiti_client is not None:
        try:
            # Query graphiti for existing episodes matching this source document ID
            if hasattr(graphiti_client, "get_episodes"):
                existing = await graphiti_client.get_episodes(source=source_document_id)
                if existing:
                    _INGESTED_HASH_CACHE.add(file_hash)
                    logger.info(f"[Idempotency] Found {len(existing)} existing episodes for '{source_document_id}' in Graphiti. Skipping.")
                    return True
        except Exception as e:
            logger.debug(f"[Idempotency] Episode store query check failed (will proceed with ingestion): {e}")

    return False


async def add_document(
    file_path: str | Path,
    region: str | None = None,
    lifecycle_stage: str | None = None,
    graphiti_client: Any = None,
    use_llm_blurbs: bool = True,
    force: bool = False,
    extra_metadata: dict[str, Any] | None = None,
    progress_callback: Any = None,
) -> list[Episode]:
    """
    Full ingestion pipeline for a single document. (DOC-11)

    Parses, segments, generates blurbs, tags metadata, and submits
    all resulting episodes to Graphiti.
    """
    path = Path(file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Document file not found: {path}")

    source_doc = path.name
    base_dir = path.parent
    inferred = infer_metadata_from_path(path, base_dir)

    final_region = region or inferred.get("region") or "GLOBAL"
    final_stage = lifecycle_stage or inferred.get("lifecycle_stage") or "FINAL"
    file_hash = calculate_sha256(path)

    # Check idempotency guard
    if await _is_already_ingested(source_doc, file_hash, graphiti_client=graphiti_client, force=force):
        return []

    # 1. Parse document using layout-aware Docling parser
    if progress_callback:
        progress_callback("parse", "running", f"Parsing layout with Docling ({path.name})...")
    print(f"[Ingestion] Parsing document: {path.name}", flush=True)
    logger.info(f"[Ingestion] Parsing document: {path.name}")
    parser = DoclingParser(ocr_enabled=False)
    conversion_result = parser.parse(path)
    docling_doc = conversion_result.document
    if progress_callback:
        progress_callback("parse", "complete", f"Parsed layout for {path.name}")

    # 2. Segment document along structural boundaries
    if progress_callback:
        progress_callback("segment", "running", f"Segmenting document ({path.name})...")
    print(f"[Ingestion] Segmenting layout for: {path.name}", flush=True)
    logger.info(f"[Ingestion] Segmenting layout for: {path.name}")
    segmenter = LayoutSegmenter()
    segments = segmenter.segment(docling_doc, doc_id=path.stem)

    if not segments:
        print(f"[Ingestion] Warning: No valid segments extracted from: {path.name}", flush=True)
        logger.warning(f"[Ingestion] No valid segments extracted from: {path.name}")
        if progress_callback:
            progress_callback("segment", "complete", f"No valid segments in {path.name}")
        return []
    if progress_callback:
        progress_callback("segment", "complete", f"Extracted {len(segments)} layout segments")

    # 3. Generate contextual blurbs
    if progress_callback:
        progress_callback("blurbs", "running", f"Generating blurbs for {len(segments)} segments...")
    blurbs: dict[str, str] = {}
    if use_llm_blurbs:
        try:
            blurb_gen = BlurbGenerator()
            # Extract full doc text for context
            full_text = getattr(docling_doc, "export_to_markdown", lambda: "")() or "\n".join(s.text for s in segments)
            blurbs = await blurb_gen.generate_blurbs(segments, full_text)
        except Exception as e:
            logger.warning(f"[Ingestion] LLM blurb generation failed ({e}). Falling back to structural heuristic blurbs.")
            blurbs = generate_blurbs_for_document(segments, doc_title=path.stem)
    else:
        blurbs = generate_blurbs_for_document(segments, doc_title=path.stem)

    if progress_callback:
        progress_callback("blurbs", "complete", f"Generated blurbs for {len(segments)} segments")

    # 4. Package metadata & build episodes
    extra = {**(inferred.get("extra") or {}), **(extra_metadata or {}), "file_hash": file_hash}
    episodes = build_episodes(
        segments,
        source_doc=source_doc,
        blurbs_by_segment_id=blurbs,
        region=final_region,
        gl_agl_stage=final_stage,
        extra=extra,
    )

    # 5. Submit high-value episodes to Graphiti client if provided (DOC-50)
    settings = get_settings()
    min_chars = getattr(settings, "skip_extraction_min_chars", 50)
    min_words = getattr(settings, "skip_extraction_min_words", 8)

    extractable_segment_ids = {
        s.segment_id for s in segments if not should_skip_extraction(s, min_chars=min_chars, min_words=min_words)
    }
    skipped_count = len(segments) - len(extractable_segment_ids)
    graph_episodes = [ep for ep in episodes if ep.segment_id in extractable_segment_ids]

    logger.info(
        f"[Ingestion] Segment breakdown for '{path.name}': {len(graph_episodes)} extractable episodes, "
        f"{skipped_count} skipped (furniture/headings/micro-fragments)."
    )
    print(
        f"[Ingestion] Segment breakdown: {len(graph_episodes)} extractable episodes, "
        f"{skipped_count} skipped low-value segments",
        flush=True,
    )

    client = graphiti_client
    if client is None:
        try:
            client = get_graphiti_client()
        except Exception:
            client = None

    if client is not None:
        if progress_callback:
            progress_callback("submit", "running", f"Submitting {len(graph_episodes)} episodes to FalkorDB...")
        print(f"[Ingestion] Submitting {len(episodes)} episodes to Graphiti (region: {final_region})...", flush=True)
        logger.info(f"[Ingestion] Submitting {len(episodes)} episodes to Graphiti (region: {final_region})...")
        entity_types = _get_cached_entity_types()
        edge_types = _get_cached_edge_types()
        edge_type_map = _get_cached_edge_type_map()
        ep_type = _get_episode_type()

        for ep in graph_episodes:
            try:
                ref_time_str = ep.metadata.timestamp or datetime.now(UTC).isoformat()
                ref_time = datetime.fromisoformat(ref_time_str.replace("Z", "+00:00"))

                await client.add_episode(
                    name=ep.episode_id,
                    episode_body=f"{ep.blurb}\n\n{ep.content}".strip(),
                    source=ep_type,
                    source_description=f"{ep.metadata.region} {ep.metadata.gl_agl_stage} segment",
                    group_id=ep.metadata.region or "GLOBAL",
                    reference_time=ref_time,
                    entity_types=entity_types,
                    edge_types=edge_types,
                    edge_type_map=edge_type_map,
                )
            except Exception as e:
                logger.error(f"[Ingestion] Failed to submit episode '{ep.episode_id}': {e}")

        if progress_callback:
            progress_callback("submit", "complete", f"Submitted {len(graph_episodes)} episodes to FalkorDB")

    _INGESTED_HASH_CACHE.add(file_hash)
    print(f"[Ingestion] Completed intake for '{path.name}' ({len(episodes)} total segments, {len(graph_episodes)} graph episodes).", flush=True)
    logger.info(f"[Ingestion] Successfully completed intake for '{path.name}' ({len(episodes)} total segments, {len(graph_episodes)} graph episodes).")
    return episodes


async def add_corpus(
    intake_dir: str | Path,
    graphiti_client: Any = None,
    use_llm_blurbs: bool = True,
    concurrency_limit: int = 2,
) -> dict[str, Any]:
    """
    Asynchronously processes and ingests an entire document corpus directory.
    """
    manifest = scan_and_generate_manifest(intake_dir)
    print(f"[Corpus Ingestion] Scanned {len(manifest)} documents from: {intake_dir}", flush=True)
    logger.info(f"[Corpus Ingestion] Scanned {len(manifest)} documents from: {intake_dir}")

    semaphore = asyncio.Semaphore(concurrency_limit)

    async def _process_entry(entry):
        async with semaphore:
            entry_name = Path(entry.source_path).name
            try:
                print(f"[Corpus Ingestion] Processing: {entry_name} (Region: {entry.region}, Stage: {entry.lifecycle_stage})...", flush=True)
                episodes = await add_document(
                    file_path=entry.source_path,
                    region=entry.region,
                    lifecycle_stage=entry.lifecycle_stage,
                    graphiti_client=graphiti_client,
                    use_llm_blurbs=use_llm_blurbs,
                    extra_metadata=entry.extra,
                )
                print(f"[Corpus Ingestion] Done: {entry_name} ({len(episodes)} episodes)", flush=True)
                return {"path": entry.source_path, "status": "success", "episodes": len(episodes)}
            except Exception as e:
                print(f"[Corpus Ingestion] Error on {entry_name}: {e}", flush=True)
                logger.error(f"[Corpus Ingestion] Failed processing '{entry.source_path}': {e}")
                return {"path": entry.source_path, "status": "error", "error": str(e), "episodes": 0}

    tasks = [_process_entry(entry) for entry in manifest]
    res_list = await asyncio.gather(*tasks)

    success_count = sum(1 for r in res_list if r["status"] == "success")
    failed_count = sum(1 for r in res_list if r["status"] == "error")
    total_episodes = sum(r["episodes"] for r in res_list)

    summary: dict[str, Any] = {
        "total_documents": len(manifest),
        "successful_documents": success_count,
        "failed_documents": failed_count,
        "total_episodes": total_episodes,
        "details": res_list,
    }
    print(f"[Corpus Ingestion] Finished corpus intake: {success_count}/{len(manifest)} succeeded ({total_episodes} total episodes).", flush=True)
    logger.info(f"[Corpus Ingestion] Finished corpus intake: {success_count}/{len(manifest)} succeeded ({total_episodes} total episodes).")
    return summary

