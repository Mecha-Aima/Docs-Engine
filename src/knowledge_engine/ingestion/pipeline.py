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
import sys
import time
import traceback
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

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
from knowledge_engine.ingestion.parsing.parser import DoclingParser, is_pdf_scanned_image
from knowledge_engine.ingestion.segmentation.chunker import LayoutSegmenter, should_skip_extraction

logger = logging.getLogger(__name__)

# Cache of ingested document SHA256 hashes to prevent redundant processing (DOC-12)
_INGESTED_HASH_CACHE: set[str] = set()

# One graph write at a time per event loop. On FalkorDB, Graphiti.add_episode()
# rebinds the shared client's driver to the episode's region graph, so two
# documents submitting concurrently (add_corpus, or two demo uploads) could
# write one region's episodes into the other's graph. Parsing and blurbs still
# run in parallel; only the submission loop is serialised.
_SUBMIT_LOCKS: dict[asyncio.AbstractEventLoop, asyncio.Lock] = {}


def _submit_lock() -> asyncio.Lock:
    """The submission lock for the running event loop."""
    return _SUBMIT_LOCKS.setdefault(asyncio.get_running_loop(), asyncio.Lock())


# Cache schema lookups (DOC-OPT-INGEST)
_ENTITY_TYPES_CACHE: dict[str, type[BaseModel]] | None = None
_EDGE_TYPES_CACHE: dict[str, type[BaseModel]] | None = None
_EDGE_TYPE_MAP_CACHE: dict[tuple[str, str], list[str]] | None = None


def _print_full_error(prefix: str, exc: BaseException) -> None:
    """Print a complete error message to stderr for prompt debugging."""
    print(f"{prefix}: {exc}", file=sys.stderr, flush=True)
    print(traceback.format_exc(), file=sys.stderr, flush=True)


def _get_cached_entity_types() -> dict[str, type[BaseModel]]:
    global _ENTITY_TYPES_CACHE
    if _ENTITY_TYPES_CACHE is None:
        _ENTITY_TYPES_CACHE = get_entity_types()
    return _ENTITY_TYPES_CACHE


def _get_cached_edge_types() -> dict[str, type[BaseModel]]:
    global _EDGE_TYPES_CACHE
    if _EDGE_TYPES_CACHE is None:
        _EDGE_TYPES_CACHE = get_edge_types()
    return _EDGE_TYPES_CACHE


def _get_cached_edge_type_map() -> dict[tuple[str, str], list[str]]:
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
    region: str | None = None,
) -> bool:
    """
    Check whether a document (by ID or SHA256 hash) has already been ingested. (DOC-12)

    The cross-process check queries FalkorDB directly for episodes whose
    provenance decodes to this source_document_id. An earlier version called
    `graphiti_client.get_episodes(source=...)`, which doesn't exist on
    `graphiti_core.Graphiti` (it has `retrieve_episodes`, whose `source`
    parameter is an `EpisodeType` enum, not a document identifier, and which
    has no built-in "all episodes for this document" query at all) --
    `hasattr` silently swallowed that, so this branch never actually ran and
    idempotency only ever worked within one process's `_INGESTED_HASH_CACHE`.
    A fresh process (new MCP server subprocess, a rerun script) would
    silently re-ingest an already-ingested document from scratch.
    """
    if force:
        return False

    if file_hash in _INGESTED_HASH_CACHE:
        logger.info(
            f"[Idempotency] Document '{source_document_id}' (hash: {file_hash[:8]}...) already ingested in session cache. Skipping."
        )
        return True

    if graphiti_client is not None and region:
        try:
            from graphiti_core.nodes import EpisodicNode

            from knowledge_engine.mcp.handlers import _driver_for_region
            from knowledge_engine.mcp.provenance import decode_provenance

            driver = await _driver_for_region(graphiti_client, region)
            existing = await EpisodicNode.get_by_group_ids(driver, [region], limit=10_000)
            match_count = 0
            for ep in existing:
                prov = decode_provenance(getattr(ep, "source_description", None))
                if prov is not None and prov.source_document_id == source_document_id:
                    match_count += 1
            if match_count:
                _INGESTED_HASH_CACHE.add(file_hash)
                logger.info(
                    f"[Idempotency] Found {match_count} existing episodes for '{source_document_id}' in Graphiti. Skipping."
                )
                return True
        except Exception as e:
            logger.debug(
                f"[Idempotency] Episode store query check failed (will proceed with ingestion): {e}"
            )

    return False


async def add_document(
    file_path: str | Path,
    region: str | None = None,
    lifecycle_stage: str | None = None,
    source_context: dict[str, str] | None = None,
    graphiti_client: Any = None,
    use_llm_blurbs: bool = True,
    force: bool = False,
    extra_metadata: dict[str, Any] | None = None,
    progress_cb: Callable[[str, str, str], None] | None = None,
) -> list[Episode]:
    """
    Full ingestion pipeline for a single document. (DOC-11)

    Parses, segments, generates blurbs, tags metadata, and submits
    all resulting episodes to Graphiti.

    progress_cb(stage, status, message) is called as each stage completes and
    once per submitted episode. Submission is sequential and LLM-bound (~20s+
    per episode on a local model), so a caller driving a UI needs per-episode
    updates -- without them a large document looks indistinguishable from a
    hung process for tens of minutes. Exceptions raised by the callback are
    swallowed: progress reporting must never abort an ingestion.
    """

    def _report(stage: str, status: str, message: str) -> None:
        if progress_cb is None:
            return
        try:
            progress_cb(stage, status, message)
        except Exception:  # noqa: BLE001
            logger.debug("[Ingestion] progress_cb raised; ignoring.", exc_info=True)

    path = Path(file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Document file not found: {path}")

    source_doc = path.name
    base_dir = path.parent
    inferred = infer_metadata_from_path(path, base_dir)

    final_region = region or inferred.get("region") or "GLOBAL"
    raw_stage = lifecycle_stage or inferred.get("lifecycle_stage")

    merged_context: dict[str, str] = dict(source_context) if source_context else {}
    if raw_stage:
        merged_context["lifecycle_stage"] = (
            str(raw_stage).strip().upper()
            if str(raw_stage).strip().upper() in ("GL", "AGL")
            else str(raw_stage).strip()
        )

    final_source_context = merged_context if merged_context else None
    final_stage = merged_context.get("lifecycle_stage") if merged_context else None

    file_hash = calculate_sha256(path)

    # Check idempotency guard
    if await _is_already_ingested(
        source_doc, file_hash, graphiti_client=graphiti_client, force=force, region=final_region
    ):
        return []

    # 1. Parse document using layout-aware Docling parser
    print(f"[Ingestion] Parsing document: {path.name}", flush=True)
    logger.info(f"[Ingestion] Parsing document: {path.name}")

    needs_vlm = await asyncio.to_thread(is_pdf_scanned_image, path)
    if needs_vlm:
        logger.info(
            f"[Ingestion] '{path.name}' detected as heavy scanned image. Enabling VLM OCR..."
        )

    # Docling model loading + layout parsing is synchronous, CPU-bound, and
    # slow (tens of seconds on a large PDF). Callers run this coroutine on a
    # shared event loop that also serves web requests, so doing it inline
    # blocks that loop start-to-finish -- every other request (graph render,
    # search, model list) hangs until the parse finishes, which reads as the
    # whole app freezing mid-ingestion. Hand it to a worker thread instead;
    # nothing in here touches the loop or the Graphiti client.
    def _parse_document() -> Any:
        parser = DoclingParser(ocr_enabled=needs_vlm)
        return parser.parse(path)

    conversion_result = await asyncio.to_thread(_parse_document)
    docling_doc = conversion_result.document
    _report("parse", "complete", f"Parsed {path.name}")

    # 2. Segment document along structural boundaries
    print(f"[Ingestion] Segmenting layout for: {path.name}", flush=True)
    logger.info(f"[Ingestion] Segmenting layout for: {path.name}")
    _report("segment", "running", "Segmenting document layout...")
    segmenter = LayoutSegmenter()
    segments = segmenter.segment(docling_doc, doc_id=path.stem)

    if not segments:
        print(f"[Ingestion] Warning: No valid segments extracted from: {path.name}", flush=True)
        logger.warning(f"[Ingestion] No valid segments extracted from: {path.name}")
        _report("segment", "error", f"No valid segments extracted from {path.name}")
        return []

    _report("segment", "complete", f"{len(segments)} segments")

    # 3. Generate contextual blurbs
    blurbs: dict[str, str] = {}
    settings = get_settings()
    _report("blurbs", "running", f"Generating contextual blurbs for {len(segments)} segments...")
    if use_llm_blurbs:
        try:
            blurb_gen = BlurbGenerator()
            # Extract full doc text for context
            full_text = getattr(docling_doc, "export_to_markdown", lambda: "")() or "\n".join(
                s.text for s in segments
            )
            blurbs = await blurb_gen.generate_blurbs(segments, full_text)
        except Exception as e:
            logger.exception("[Ingestion] LLM blurb generation failed.")
            _print_full_error("[Ingestion][ERROR] LLM blurb generation failed", e)
            _report("blurbs", "error", f"Blurb generation failed: {e}")
            raise
    else:
        blurbs = generate_blurbs_for_document(segments, doc_title=path.stem)
    _report("blurbs", "complete", f"{len(blurbs)} blurbs")

    # 4. Package metadata & build episodes
    extra = {**(inferred.get("extra") or {}), **(extra_metadata or {}), "file_hash": file_hash}
    episodes = build_episodes(
        segments,
        source_doc=source_doc,
        blurbs_by_segment_id=blurbs,
        region=final_region,
        gl_agl_stage=final_stage,
        source_context=final_source_context,
        extra=extra,
    )

    # 5. Submit high-value episodes to Graphiti client if provided (DOC-50)
    min_chars = getattr(settings, "skip_extraction_min_chars", 50)
    min_words = getattr(settings, "skip_extraction_min_words", 8)

    extractable_segment_ids = {
        s.segment_id
        for s in segments
        if not should_skip_extraction(s, min_chars=min_chars, min_words=min_words)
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
        print(
            f"[Ingestion] Submitting {len(graph_episodes)} episodes to Graphiti (region: {final_region})...",
            flush=True,
        )
        logger.info(
            f"[Ingestion] Submitting {len(graph_episodes)} episodes to Graphiti (region: {final_region})..."
        )
        entity_types = _get_cached_entity_types()
        edge_types = _get_cached_edge_types()
        edge_type_map = _get_cached_edge_type_map()
        ep_type = _get_episode_type()
        submission_errors: list[str] = []

        from knowledge_engine.mcp.provenance import Provenance, encode_provenance

        # Deliberately one episode at a time, not batched/parallel. Tried
        # add_episode_bulk() (batches of 4, matching LM Studio's PARALLEL slot
        # count) and measured it directly against this document: ~21.6s/episode
        # vs. ~25.6s/episode sequential -- roughly 16% faster, not the ~4x
        # hoped for, because the actual bottleneck is the RTX 4070's finite
        # generation compute, not request queuing/round-trip latency. Running
        # 4 generations "concurrently" through one GPU mostly just interleaves
        # them rather than multiplying throughput.
        #
        # That marginal gain isn't worth what it costs: add_episode_bulk()
        # extracts a batch via asyncio.gather() with the library default
        # return_exceptions=False (graphiti_core/helpers.py, semaphore_gather),
        # so one episode in a batch exhausting its retries discards the
        # already-completed work of the other episodes in that same batch, not
        # just the failed one. Sequential keeps that blast radius at exactly
        # one episode, which is worth far more than 16% given local models
        # aren't as failure-free as a hosted API.
        total_to_submit = len(graph_episodes)
        _report("submit", "running", f"Submitting 0/{total_to_submit} episodes...")
        async with _submit_lock():
            for idx, ep in enumerate(graph_episodes, start=1):
                print(
                    f"[Ingestion] Submitting episode {idx}/{total_to_submit}: {ep.episode_id} "
                    f"(this calls the LLM for entity/edge extraction + dedup, real local models can "
                    f"take several seconds to a minute per episode)...",
                    flush=True,
                )
                _report(
                    "submit",
                    "running",
                    f"Extracting entities & relationships — episode {idx}/{total_to_submit}"
                    + (f" ({len(submission_errors)} failed)" if submission_errors else ""),
                )
                episode_start = time.monotonic()
                try:
                    ref_time_str = ep.metadata.timestamp or datetime.now(UTC).isoformat()
                    ref_time = datetime.fromisoformat(ref_time_str.replace("Z", "+00:00"))

                    stage_val = ep.metadata.gl_agl_stage

                    prov_rec = Provenance(
                        source_document_id=path.name,
                        source_filename=path.name,
                        region=getattr(ep.metadata, "region", None) or final_region,
                        lifecycle_stage=stage_val,
                        source_context=ep.metadata.source_context or final_source_context,
                        section_path=str(getattr(ep.metadata, "section_path", "") or ""),
                        page_start=getattr(ep.metadata, "page_number", None),
                        page_end=getattr(ep.metadata, "page_number", None),
                        content_type=str(getattr(ep, "segment_type", "paragraph") or "paragraph"),
                    )

                    await client.add_episode(
                        name=ep.episode_id,
                        episode_body=f"{ep.blurb}\n\n{ep.content}".strip(),
                        source=ep_type,
                        source_description=encode_provenance(prov_rec),
                        group_id=ep.metadata.region or final_region,
                        reference_time=ref_time,
                        entity_types=entity_types,
                        edge_types=edge_types,
                        edge_type_map=edge_type_map,
                    )
                    elapsed = time.monotonic() - episode_start
                    print(
                        f"[Ingestion] Episode {idx}/{total_to_submit} done in {elapsed:.1f}s: {ep.episode_id}",
                        flush=True,
                    )
                except Exception as e:
                    elapsed = time.monotonic() - episode_start
                    error_header = (
                        f"[Ingestion][ERROR] Failed to submit episode '{ep.episode_id}' "
                        f"({idx}/{total_to_submit}, after {elapsed:.1f}s)"
                    )
                    logger.exception(error_header)
                    _print_full_error(error_header, e)
                    submission_errors.append(f"{ep.episode_id}: {e}")

        if submission_errors:
            # Deliberately not fatal: raising here used to discard the whole
            # document over a single episode failure (e.g. one local-model
            # hiccup on episode 36/96 aborted all 96, even the 35 already
            # committed to FalkorDB). Individual add_episode() calls commit
            # independently, so whatever succeeded above is already durable --
            # the only thing a hard failure here achieved was hiding that from
            # the caller and reporting total loss instead of partial success.
            error_summary = "\n".join(f"- {item}" for item in submission_errors[:10])
            logger.warning(
                "[Ingestion] %d/%d episodes failed to submit for '%s'; the other "
                "%d succeeded and are already in FalkorDB. Failures:\n%s",
                len(submission_errors),
                total_to_submit,
                path.name,
                total_to_submit - len(submission_errors),
                error_summary,
            )
            print(
                f"[Ingestion] WARNING: {len(submission_errors)}/{total_to_submit} episodes "
                f"failed for '{path.name}' ({total_to_submit - len(submission_errors)} succeeded).",
                flush=True,
            )
            _report(
                "submit",
                "complete",
                f"{total_to_submit - len(submission_errors)}/{total_to_submit} episodes saved "
                f"({len(submission_errors)} failed)",
            )
        else:
            _report("submit", "complete", f"{total_to_submit} episodes saved to FalkorDB")

    # Marked ingested even on partial failure: re-running without force=True
    # would otherwise re-submit the segments that already succeeded, creating
    # duplicate episodes/facts for them (there is no episode-level idempotency
    # key, only document-level). A caller that wants to retry the failed
    # subset must pass force=True and accept that the succeeded subset gets
    # re-submitted too.
    _INGESTED_HASH_CACHE.add(file_hash)
    print(
        f"[Ingestion] Completed intake for '{path.name}' ({len(episodes)} total segments, {len(graph_episodes)} graph episodes).",
        flush=True,
    )
    logger.info(
        f"[Ingestion] Successfully completed intake for '{path.name}' ({len(episodes)} total segments, {len(graph_episodes)} graph episodes)."
    )
    return list(episodes)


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

    async def _process_entry(entry: Any) -> dict[str, Any]:
        async with semaphore:
            entry_name = Path(entry.source_path).name
            try:
                print(
                    f"[Corpus Ingestion] Processing: {entry_name} (Region: {entry.region}, Stage: {entry.lifecycle_stage})...",
                    flush=True,
                )
                episodes = await add_document(
                    file_path=entry.source_path,
                    region=entry.region,
                    lifecycle_stage=entry.lifecycle_stage,
                    graphiti_client=graphiti_client,
                    use_llm_blurbs=use_llm_blurbs,
                    extra_metadata=entry.extra,
                )
                print(
                    f"[Corpus Ingestion] Done: {entry_name} ({len(episodes)} episodes)", flush=True
                )
                return {"path": entry.source_path, "status": "success", "episodes": len(episodes)}
            except Exception as e:
                print(f"[Corpus Ingestion] Error on {entry_name}: {e}", flush=True)
                logger.error(f"[Corpus Ingestion] Failed processing '{entry.source_path}': {e}")
                return {
                    "path": entry.source_path,
                    "status": "error",
                    "error": str(e),
                    "episodes": 0,
                }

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
    print(
        f"[Corpus Ingestion] Finished corpus intake: {success_count}/{len(manifest)} succeeded ({total_episodes} total episodes).",
        flush=True,
    )
    logger.info(
        f"[Corpus Ingestion] Finished corpus intake: {success_count}/{len(manifest)} succeeded ({total_episodes} total episodes)."
    )
    return summary
