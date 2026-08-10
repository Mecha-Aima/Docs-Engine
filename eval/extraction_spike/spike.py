"""
Phase 0 validation spike — runner  (DOC-33)
=============================================
Loads the 18 chunks in `sample_chunks.yaml` into a real graph database via
Graphiti and checks the three things the whole "build on Graphiti" decision
rests on (implementation plan §9):

    (a) custom entity/edge types behave as documented
    (b) group_id partitioning gives region-scoped AND cross-region queries
    (c) a GL -> AGL contradiction triggers temporal supersession

...plus a fourth that the plan implies but does not list, and that turns out
to be the one with a real constraint behind it:

    (d) provenance survives the round trip — a fact retrieved from the graph
        can still name its source document, region, and lifecycle stage

Two modes
---------
    --mode live      (default) Real LLM extraction. Requires LLM_API_KEY.
                     This is the only mode that validates (a) and that
                     validates (c) *as Graphiti's own behaviour*.

    --mode offline   No LLM, no API key, no cost. Writes the hand-authored
                     `facts:` triples from the YAML straight into the graph
                     with a deterministic local embedder.

What offline mode does and does not prove — read this before quoting it
------------------------------------------------------------------------
It DOES prove: the driver connects; episodes and typed edges persist and
read back; group_id scoping works in hybrid search; provenance survives the
round trip; the MCP handlers correctly surface supersession and citations.

It does NOT prove (c). Offline mode sets `invalid_at` itself, so it only
exercises the *read* path. Whether Graphiti automatically closes the 1.8 m
edge when the 2.5 m AGL fact arrives is a property of its extraction and
invalidation pipeline, and only `--mode live` can answer it.

Usage
-----
    uv run python eval/extraction_spike/spike.py --mode offline
    uv run python eval/extraction_spike/spike.py --mode live
    uv run python eval/extraction_spike/spike.py --mode live --clear

`--clear` wipes the target graph first. The spike writes into a separate
database (`FALKORDB_DATABASE=spike` by default) so it never touches whatever
is in the main graph.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import logging
import struct
import sys
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

SPIKE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SPIKE_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(SPIKE_DIR))

from spike_schema import EDGE_TYPE_MAP, EDGE_TYPES, ENTITY_TYPES  # noqa: E402

from knowledge_engine import config as ke_config  # noqa: E402
from knowledge_engine.mcp import handlers  # noqa: E402
from knowledge_engine.mcp.provenance import (  # noqa: E402
    Provenance,
    decode_provenance,
    encode_provenance,
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("spike")

CHUNKS_PATH = SPIKE_DIR / "sample_chunks.yaml"


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------

_results: list[tuple[str, bool, str]] = []


def header(text: str) -> None:
    print(f"\n{'=' * 78}\n{text}\n{'=' * 78}")


def check(label: str, passed: bool, detail: str = "") -> bool:
    _results.append((label, passed, detail))
    mark = "PASS" if passed else "FAIL"
    print(f"  [{mark}] {label}")
    if detail:
        for line in detail.splitlines():
            print(f"         {line}")
    return passed


def note(text: str) -> None:
    print(f"  ...  {text}")


# ---------------------------------------------------------------------------
# Offline components
# ---------------------------------------------------------------------------


# These must be real subclasses, not duck-typed stand-ins: Graphiti's
# `GraphitiClients` is a Pydantic model whose fields are validated with
# `is_instance_of`, so a structurally-compatible object is rejected at
# construction time.
from graphiti_core.cross_encoder.client import CrossEncoderClient  # noqa: E402
from graphiti_core.embedder.client import EmbedderClient, EmbedderConfig  # noqa: E402
from graphiti_core.llm_client.client import LLMClient  # noqa: E402


class DeterministicEmbedder(EmbedderClient):
    """
    A local, dependency-free stand-in for a real embedding provider.

    Embeds the *token set* of a string rather than the string itself: each
    lowercased token is hashed to a fixed slot pattern and accumulated, so
    two texts sharing vocabulary land near each other in cosine distance.
    That is enough for the semantic leg of hybrid search to rank
    "collision avoidance" above "go live date" on a corpus this size.

    It is NOT a semantic model — it cannot match "side approach detection"
    to "proximity sensor" the way a real embedder would. Cross-region
    entity resolution (§5.5) therefore cannot be assessed offline; that
    needs --mode live.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.config = EmbedderConfig(embedding_dim=dim)

    def _vector(self, text: str) -> list[float]:
        acc = [0.0] * self.dim
        tokens = [t for t in "".join(c if c.isalnum() else " " for c in text.lower()).split() if t]
        for token in tokens or [""]:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=16).digest()
            # Two independent slots per token keeps collisions from dominating.
            for offset in (0, 8):
                slot_seed, sign_seed = struct.unpack("<II", digest[offset : offset + 8])
                acc[slot_seed % self.dim] += 1.0 if sign_seed % 2 else -1.0
        norm = sum(v * v for v in acc) ** 0.5 or 1.0
        return [v / norm for v in acc]

    async def create(self, input_data: Any) -> list[float]:
        if isinstance(input_data, list) and input_data and isinstance(input_data[0], str):
            return self._vector(" ".join(input_data))
        return self._vector(str(input_data))

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in input_data_list]


class UnusedLLM(LLMClient):
    """
    Placeholder LLM for offline mode.

    Graphiti requires *an* llm_client at construction, but offline mode never
    calls extraction. Raising loudly here means that if a code path does
    reach the LLM, the run fails visibly instead of quietly making a network
    call the mode promised not to make.
    """

    def __init__(self) -> None:
        super().__init__(config=None, cache=False)

    async def _generate_response(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError(
            "Offline mode attempted an LLM call. Offline mode must not reach extraction; "
            "re-run with --mode live if you want real extraction."
        )


class UnusedReranker(CrossEncoderClient):
    """Cross-encoder placeholder. The RRF search recipes never call it."""

    async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
        raise RuntimeError("Offline mode attempted a cross-encoder call.")


# ---------------------------------------------------------------------------
# Chunk loading
# ---------------------------------------------------------------------------


def _as_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if hasattr(value, "year"):  # datetime.date from the YAML loader
        return datetime(value.year, value.month, value.day, tzinfo=UTC)
    return datetime.fromisoformat(str(value)).replace(tzinfo=UTC)


class Chunk:
    def __init__(self, raw: dict[str, Any]) -> None:
        self.id: str = raw["id"]
        self.text: str = raw["text"].strip()
        self.facts: list[dict[str, Any]] = raw.get("facts", []) or []
        self.document_date = _as_datetime(raw["document_date"])
        self.provenance = Provenance(
            source_document_id=raw["source_document_id"],
            source_filename=raw["source_filename"],
            region=raw["region"],
            lifecycle_stage=raw["lifecycle_stage"],
            section_path=raw.get("section_path", ""),
            page_start=raw.get("page_start"),
            page_end=raw.get("page_end"),
            content_type=raw.get("content_type", "paragraph"),
            document_date=self.document_date,
            ingestion_timestamp=datetime.now(UTC),
        )

    @property
    def region(self) -> str:
        return self.provenance.region

    @property
    def lifecycle_stage(self) -> str:
        return self.provenance.lifecycle_stage


def load_chunks() -> list[Chunk]:
    with CHUNKS_PATH.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return [Chunk(raw) for raw in data["chunks"]]


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------


async def ingest_live(graphiti: Any, chunks: Iterable[Chunk]) -> dict[str, str]:
    """
    Ingest via the real pipeline: add_episode with custom entity/edge types.

    Sequential and awaited one at a time — Graphiti's own guidance, and it
    matters here specifically: episode N's extraction sees the entities
    resolved by episodes 1..N-1, which is what lets the AGL update recognise
    the GL fact it contradicts.
    """
    from graphiti_core.nodes import EpisodeType

    episode_uuids: dict[str, str] = {}
    for index, chunk in enumerate(chunks, start=1):
        print(f"  [{index:2d}] {chunk.id} ({chunk.region}/{chunk.lifecycle_stage}) ...", end="")
        sys.stdout.flush()
        result = await graphiti.add_episode(
            name=chunk.provenance.episode_name(),
            episode_body=chunk.text,
            source_description=encode_provenance(chunk.provenance),
            reference_time=chunk.document_date,
            source=EpisodeType.text,
            group_id=chunk.region,
            entity_types=ENTITY_TYPES,
            edge_types=EDGE_TYPES,
            edge_type_map=EDGE_TYPE_MAP,
        )
        episode_uuids[chunk.id] = result.episode.uuid
        print(f" {len(result.nodes):2d} entities, {len(result.edges):2d} facts")
    return episode_uuids


async def ingest_offline(graphiti: Any, chunks: list[Chunk]) -> dict[str, str]:
    """
    Write episodes and their hand-authored triples directly, with no LLM.

    Entity identity is by (region, name): a name repeated within a region is
    the same node, so MY-GL-003 and MY-AGL-011 both attach to one "Lateral
    Obstacle Alert". Across regions the nodes stay separate, which is
    faithful to how group_id partitioning actually behaves.

    Every write goes through a per-region driver clone, mirroring what
    `Graphiti.add_episode()` does internally. On FalkorDB a group_id IS a
    separate graph, so writing through the base driver would put all three
    regions in one graph and make every region-scoped query return nothing.
    """
    from graphiti_core.edges import EntityEdge, EpisodicEdge
    from graphiti_core.nodes import EntityNode, EpisodeType, EpisodicNode

    def driver_for(region: str) -> Any:
        base = graphiti.driver
        return base if getattr(base, "_database", None) == region else base.clone(database=region)

    episode_uuids: dict[str, str] = {}
    entity_cache: dict[tuple[str, str], EntityNode] = {}
    # (region, source, relation, target) -> the edge, so a later AGL fact can
    # find and close the GL fact it supersedes.
    edge_index: dict[tuple[str, str, str, str], EntityEdge] = {}
    superseded = 0

    for index, chunk in enumerate(chunks, start=1):
        now = datetime.now(UTC)
        driver = driver_for(chunk.region)
        episode = EpisodicNode(
            name=chunk.provenance.episode_name(),
            group_id=chunk.region,
            labels=[],
            source=EpisodeType.text,
            content=chunk.text,
            source_description=encode_provenance(chunk.provenance),
            created_at=now,
            valid_at=chunk.document_date,
        )
        await episode.save(driver)
        episode_uuids[chunk.id] = episode.uuid

        touched_entities: list[EntityNode] = []
        edge_uuids: list[str] = []

        for spec in chunk.facts:
            nodes: list[EntityNode] = []
            for role in ("source", "target"):
                name = spec[role]["name"]
                label = spec[role]["type"]
                key = (chunk.region, name)
                node = entity_cache.get(key)
                if node is None:
                    node = EntityNode(
                        name=name,
                        group_id=chunk.region,
                        labels=["Entity", label],
                        summary=f"{label} referenced in {chunk.provenance.source_filename}.",
                        created_at=now,
                    )
                    await node.generate_name_embedding(graphiti.embedder)
                    await node.save(driver)
                    entity_cache[key] = node
                nodes.append(node)
                touched_entities.append(node)

            source_node, target_node = nodes
            relation = spec["relation"]

            edge = EntityEdge(
                group_id=chunk.region,
                source_node_uuid=source_node.uuid,
                target_node_uuid=target_node.uuid,
                name=relation,
                fact=spec["fact"],
                episodes=[episode.uuid],
                created_at=now,
                valid_at=chunk.document_date,
            )
            await edge.generate_embedding(graphiti.embedder)
            await edge.save(driver)
            edge_uuids.append(edge.uuid)

            key = (chunk.region, source_node.name, relation, target_node.name)
            prior = edge_index.get(key)
            if spec.get("supersedes") and prior is not None:
                # Close the earlier fact's validity window instead of deleting
                # it — the shape Graphiti produces on its own in live mode.
                prior.invalid_at = chunk.document_date
                prior.expired_at = now
                await prior.save(driver)
                superseded += 1
            edge_index[key] = edge

        # MENTIONS edges are what EpisodicNode.get_by_entity_node_uuid walks,
        # and therefore what makes entity-level provenance resolvable at all.
        for node in {n.uuid: n for n in touched_entities}.values():
            await EpisodicEdge(
                group_id=chunk.region,
                source_node_uuid=episode.uuid,
                target_node_uuid=node.uuid,
                created_at=now,
            ).save(driver)

        episode.entity_edges = edge_uuids
        await episode.save(driver)

        print(
            f"  [{index:2d}] {chunk.id} ({chunk.region}/{chunk.lifecycle_stage}) "
            f"... {len(edge_uuids):2d} facts"
        )

    note(f"offline supersessions applied by the spike itself: {superseded}")
    return episode_uuids


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

REGIONS = ["MY", "AU", "UK"]


async def check_a_custom_types(graphiti: Any, mode: str) -> None:
    header("CHECK (a) — custom entity and edge types")

    from graphiti_core.nodes import EntityNode

    nodes: list[Any] = []
    for region in REGIONS:
        # Per-region driver: on FalkorDB each group_id is its own graph.
        driver = await handlers._driver_for_region(graphiti, region)
        nodes.extend(await EntityNode.get_by_group_ids(driver, [region]))

    observed_labels = sorted({label for node in nodes for label in node.labels} - {"Entity"})
    expected = set(ENTITY_TYPES)
    matched = expected & set(observed_labels)

    check(
        "entities were created and carry custom type labels",
        bool(matched),
        f"{len(nodes)} entities; labels seen: {', '.join(observed_labels) or '(none)'}",
    )

    missing = sorted(expected - matched)
    if missing:
        note(f"declared but never used: {', '.join(missing)}")

    response = await handlers.search_entities(
        graphiti, query="collision avoidance", limit=5, known_regions=REGIONS
    )
    check(
        "search_entities returns typed entities",
        response.ok and bool(response.results),
        (
            f"error={response.error.code.value}"
            if response.error
            else "; ".join(f"{r.name} {r.labels}" for r in response.results[:3])
        ),
    )

    # Schema governance (§5.2): open extraction is allowed to invent edge
    # types, and those are supposed to be logged for human review before being
    # promoted into the enforced vocabulary. Surfacing them here is the first
    # half of that loop — without it, new types enter the graph unnoticed.
    from graphiti_core.edges import EntityEdge

    edges: list[Any] = []
    for region in REGIONS:
        driver = await handlers._driver_for_region(graphiti, region)
        edges.extend(await EntityEdge.get_by_group_ids(driver, [region]))

    observed_edges = sorted({edge.name for edge in edges if edge.name})
    off_schema = sorted(set(observed_edges) - set(EDGE_TYPES))

    check(
        "edges were created and use the declared edge vocabulary",
        bool(set(observed_edges) & set(EDGE_TYPES)),
        f"{len(edges)} edges; in-schema: {', '.join(sorted(set(observed_edges) & set(EDGE_TYPES)))}",
    )
    if off_schema:
        note(
            f"OFF-SCHEMA edge types proposed by extraction ({len(off_schema)}): "
            + ", ".join(off_schema)
        )
        note("These are DOC-22 governance input — review before promoting (plan §5.2).")

    if mode == "offline":
        note(
            "labels above were set by the spike, not by an LLM. Whether extraction "
            "*chooses* the right type is a --mode live question."
        )


async def check_b_group_scoping(graphiti: Any) -> None:
    header("CHECK (b) — group_id (region) partitioning")

    scoped = await handlers.search_facts(
        graphiti,
        query="side approach detection lateral flank warning",
        group_ids=["MY"],
        limit=10,
        known_regions=REGIONS,
    )
    cross = await handlers.search_facts(
        graphiti,
        query="side approach detection lateral flank warning",
        limit=10,
        known_regions=REGIONS,
    )

    check(
        "region-scoped search returns only that region",
        scoped.ok and all(r.group_id == "MY" for r in scoped.results),
        f"{len(scoped.results)} hits, regions: {sorted({r.group_id for r in scoped.results})}",
    )

    cross_regions = sorted({r.group_id for r in cross.results})
    check(
        "cross-region search spans more than one region",
        cross.ok and len(cross_regions) > 1,
        f"{len(cross.results)} hits, regions: {cross_regions}",
    )

    au_hits = [r for r in cross.results if r.group_id == "AU"]
    check(
        "the §1 scenario: the answer Malaysia lacks is found in Australia",
        bool(au_hits),
        (
            f"top AU fact: {au_hits[0].fact[:110]}"
            if au_hits
            else "no AU facts surfaced for the side-approach query"
        ),
    )

    bad = await handlers.search_facts(
        graphiti, query="anything", group_ids=["ZZ"], known_regions=REGIONS
    )
    check(
        "an unknown region code is rejected, not silently empty",
        (not bad.ok) and bad.error is not None and bad.error.code.value == "INVALID_ARGUMENT",
        f"error={bad.error.code.value if bad.error else 'none'}",
    )


async def check_c_temporal(graphiti: Any, mode: str) -> None:
    header("CHECK (c) — GL -> AGL temporal supersession")

    current = await handlers.search_facts(
        graphiti,
        query="Lateral Obstacle Alert trigger distance threshold",
        group_ids=["MY"],
        limit=10,
        known_regions=REGIONS,
    )
    historical = await handlers.search_facts(
        graphiti,
        query="Lateral Obstacle Alert trigger distance threshold",
        group_ids=["MY"],
        limit=10,
        include_superseded=True,
        known_regions=REGIONS,
    )

    def by_stage(results: list[Any], stage: str) -> list[Any]:
        """
        Select facts by the lifecycle stage of their source document.

        Keyed on provenance rather than on substrings in the fact text: the
        AGL fact reads "...triggers at 2.5 m, increased from 1.8 m...", so a
        naive `"1.8 m" in fact` test matches the *replacement* as well as the
        thing it replaced. Provenance is the unambiguous discriminator, and
        using it here also exercises the join under test in check (d).
        """
        return [
            r
            for r in results
            if any(p.record and p.record.lifecycle_stage == stage for p in r.provenance)
        ]

    def about_the_old_threshold(results: list[Any]) -> list[Any]:
        """
        Narrow to the GL fact that the AGL document actually contradicts.

        Two filters, both needed. Lifecycle stage alone is too broad: the GL
        specification also states things the AGL update never touches ("the
        Lateral Obstacle Alert uses the LRR-220 radar"), and those *should*
        stay current — asserting that no GL-sourced fact survives would
        wrongly demand that an AGL document invalidate its whole predecessor.
        The "1.8" filter alone is too broad the other way: the AGL fact itself
        says "supersedes the 1.8 m threshold". Together they pick out exactly
        the superseded claim.
        """
        return [r for r in by_stage(results, "GL") if "1.8" in r.fact]

    current_agl = by_stage(current.results, "AGL")
    current_superseded = about_the_old_threshold(current.results)
    historical_gl = about_the_old_threshold(historical.results) or by_stage(
        historical.results, "GL"
    )

    check(
        "the AGL revision is returned as current",
        bool(current_agl),
        (
            f"{len(current.results)} current facts; top AGL: {current_agl[0].fact[:100]}"
            if current_agl
            else f"{len(current.results)} current facts, none from an AGL document"
        ),
    )
    check(
        "the superseded GL threshold is NOT returned as current",
        not current_superseded,
        "filtered out by invalid_at/expired_at"
        if not current_superseded
        else f"still current: {current_superseded[0].fact[:110]}",
    )

    closed = [r for r in historical_gl if r.temporal.invalid_at is not None]
    check(
        "a GL fact was closed, not deleted (temporal supersession fired)",
        bool(closed),
        (
            f"fact: {closed[0].fact[:80]}\n"
            f"valid_at={closed[0].temporal.valid_at} invalid_at={closed[0].temporal.invalid_at}"
            if closed
            else "no GL-sourced fact carries invalid_at, even with include_superseded=True"
        ),
    )

    if mode == "offline":
        note(
            "OFFLINE CAVEAT: the spike set invalid_at itself. This validates the read "
            "path only. Graphiti's automatic invalidation is a --mode live result."
        )


async def check_d_provenance(graphiti: Any) -> None:
    header("CHECK (d) — provenance survives the round trip")

    response = await handlers.search_facts(
        graphiti, query="radar sensor detection", limit=10, known_regions=REGIONS
    )
    check(
        "search returned facts to inspect",
        response.ok and bool(response.results),
        f"{len(response.results)} facts",
    )
    if not response.results:
        return

    with_provenance = [r for r in response.results if r.provenance]
    decoded = [r for r in with_provenance if any(p.available for p in r.provenance)]

    check(
        "every fact carries at least one provenance entry",
        len(with_provenance) == len(response.results),
        f"{len(with_provenance)}/{len(response.results)}",
    )
    check(
        "provenance decodes to structured fields, not just raw text",
        len(decoded) == len(response.results),
        f"{len(decoded)}/{len(response.results)} decoded",
    )

    if decoded:
        sample = decoded[0].provenance[0]
        record = sample.record
        assert record is not None
        check(
            "decoded provenance has region, lifecycle stage, document, and section",
            all(
                [
                    record.region,
                    record.lifecycle_stage in ("GL", "AGL"),
                    record.source_filename,
                    record.section_path,
                ]
            ),
            f"citation: {sample.citation}",
        )

    episodes = await handlers.list_episodes(graphiti, limit=50, known_regions=REGIONS)
    round_tripped = [e for e in episodes.results if e.provenance.available]
    check(
        "every episode's source_description round-trips through the database",
        episodes.ok and len(round_tripped) == len(episodes.results) and bool(episodes.results),
        f"{len(round_tripped)}/{len(episodes.results)} episodes decoded",
    )

    stages = {e.provenance.record.lifecycle_stage for e in round_tripped if e.provenance.record}
    check(
        "both GL and AGL lifecycle stages are represented and distinguishable",
        stages == {"GL", "AGL"},
        f"stages found: {sorted(stages)}",
    )


async def check_degradation() -> None:
    header("CHECK (e) — provenance failure is visible, not silent")

    check(
        "a non-JSON source_description decodes to None rather than raising",
        decode_provenance("Some human wrote this by hand") is None,
    )
    check(
        "an unrecognised schema version is refused",
        decode_provenance('{"ke_provenance":999,"region":"MY"}') is None,
    )
    check(
        "a valid record round-trips exactly",
        (lambda p: decode_provenance(encode_provenance(p)) == p)(
            Provenance(
                source_document_id="d1",
                source_filename="f.pdf",
                region="MY",
                lifecycle_stage="GL",
                section_path="1.1",
                document_date=datetime(2025, 3, 14, tzinfo=UTC),
            )
        ),
    )


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------


def build_graphiti(mode: str, database: str) -> Any:
    from graphiti_core import Graphiti

    settings = ke_config.get_settings()
    settings.falkordb_database = database
    driver = ke_config.build_graph_driver(settings)

    if mode == "offline":
        return Graphiti(
            graph_driver=driver,
            llm_client=UnusedLLM(),
            embedder=DeterministicEmbedder(),
            cross_encoder=UnusedReranker(),
        )

    if not settings.llm_api_key:
        raise SystemExit(
            "LLM_API_KEY is not set, so --mode live cannot run.\n"
            "Either set it in .env, or run: --mode offline"
        )

    return Graphiti(
        graph_driver=driver,
        llm_client=ke_config.build_llm_client(settings),
        embedder=ke_config.build_embedder(settings),
        # Must be explicit. Graphiti's default is OpenAIRerankerClient(), whose
        # constructor raises `OpenAIError: Missing credentials` unless
        # OPENAI_API_KEY is in the environment — regardless of which provider
        # is actually configured.
        cross_encoder=ke_config.build_cross_encoder(settings),
    )


async def clear_graph(graphiti: Any) -> None:
    """
    Wipe every graph the spike writes to.

    One `clear_data(graphiti.driver)` is not enough: each region is its own
    FalkorDB graph, so the default database would be emptied while MY/AU/UK
    kept their contents and a re-run would double up.
    """
    from graphiti_core.utils.maintenance.graph_data_operations import clear_data

    for region in [None, *REGIONS]:
        driver = await handlers._driver_for_region(graphiti, region)
        await clear_data(driver)
    note(f"cleared: default + {', '.join(REGIONS)}")


async def run(mode: str, database: str, clear: bool) -> int:
    chunks = load_chunks()

    header(f"PHASE 0 VALIDATION SPIKE — mode={mode}, database={database!r}")
    print(f"  {len(chunks)} chunks: " + ", ".join(sorted({c.region for c in chunks})))
    print(
        "  lifecycle: "
        + ", ".join(
            f"{stage}={sum(1 for c in chunks if c.lifecycle_stage == stage)}"
            for stage in ("GL", "AGL")
        )
    )

    graphiti = build_graphiti(mode, database)
    try:
        await ke_config.ensure_indices(graphiti)
        if clear:
            await clear_graph(graphiti)
            await ke_config.ensure_indices(graphiti)

        header("INGESTION")
        started = datetime.now(UTC)
        if mode == "offline":
            await ingest_offline(graphiti, chunks)
        else:
            await ingest_live(graphiti, chunks)
        elapsed = datetime.now(UTC) - started
        note(f"ingestion took {elapsed.total_seconds():.1f}s")

        await check_a_custom_types(graphiti, mode)
        await check_b_group_scoping(graphiti)
        await check_c_temporal(graphiti, mode)
        await check_d_provenance(graphiti)
        await check_degradation()
    finally:
        # Every FalkorDriver.clone() constructs a new FalkorDriver, and that
        # constructor schedules build_indices_and_constraints() as a fire-and-
        # forget task. Region routing therefore leaves one such task per
        # region in flight; closing the connection underneath them produces a
        # wall of "Task exception was never retrieved" noise that looks like a
        # failure and is not. Let them settle first.
        pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await graphiti.close()

    header("SUMMARY")
    failed = [label for label, passed, _ in _results if not passed]
    for label, passed, _ in _results:
        print(f"  {'PASS' if passed else 'FAIL'}  {label}")
    print(f"\n  {len(_results) - len(failed)}/{len(_results)} checks passed")
    if failed:
        print("\n  Failing checks:")
        for label in failed:
            print(f"    - {label}")
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 0 validation spike")
    parser.add_argument("--mode", choices=["live", "offline"], default="live")
    parser.add_argument(
        "--database",
        default="spike",
        help="FalkorDB database name; kept separate from the main graph.",
    )
    parser.add_argument("--clear", action="store_true", help="Wipe the graph before ingesting.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.INFO)

    return asyncio.run(run(args.mode, args.database, args.clear))


if __name__ == "__main__":
    raise SystemExit(main())
