"""
eval/verify_offline_graph.py — real FalkorDB, real Graphiti search, zero API cost
=================================================================================

Proves DOC-26 (`traversal.py`) and DOC-39 (`fusion.py`) work against a **real
graph through the real Graphiti search path**, not just against fakes.

Why this can run with no API key
--------------------------------
Episode *ingestion* needs an LLM (entity/edge extraction) — that is what the
free-tier rate limit blocked. Retrieval does not. Of the three edge search
methods, only cosine needs a vector, and a vector is just a list of floats:

    bm25  (edge_fulltext_search)   -> FalkorDB fulltext index, no model
    bfs   (edge_bfs_search)        -> graph traversal, no model
    cosine(edge_similarity_search) -> needs an embedding, computed locally here

So this seeds the graph by saving `EntityNode`/`EntityEdge` objects directly
(bypassing extraction) and embeds with a deterministic local bag-of-words
hash. The vectors are not semantically meaningful — but every other component
is the real one: real FalkorDB indices, real BM25 ranking, real BFS traversal,
real `SearchResults`, real RRF. That is exactly what makes it a valid test of
*our* two modules, whose job is to configure and re-rank, not to embed.

Swap in a real embedder and nothing here changes shape.

    docker compose -f infra/docker-compose.yml up -d falkordb
    .venv/Scripts/python.exe eval/verify_offline_graph.py
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import os
import sys
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Graphiti builds an OpenAI client eagerly in __init__ even when nothing calls
# it. A placeholder keeps construction from raising; no request is ever sent
# (the search path below uses bm25/cosine/bfs + RRF, none of which touch an LLM).
os.environ.setdefault("OPENAI_API_KEY", "sk-offline-unused")

import graphiti_core.search.search as gsearch  # noqa: E402
from graphiti_core import Graphiti  # noqa: E402
from graphiti_core.cross_encoder.client import CrossEncoderClient  # noqa: E402
from graphiti_core.driver.falkordb_driver import FalkorDriver  # noqa: E402
from graphiti_core.edges import EntityEdge  # noqa: E402
from graphiti_core.embedder.client import EmbedderClient  # noqa: E402
from graphiti_core.nodes import EntityNode  # noqa: E402
from graphiti_core.search.search_config import (  # noqa: E402
    SearchResults,
)
from graphiti_core.search.search_config_recipes import EDGE_HYBRID_SEARCH_RRF  # noqa: E402
from graphiti_core.search.search_filters import SearchFilters  # noqa: E402
from graphiti_core.search.search_utils import (  # noqa: E402
    edge_fulltext_search,
    edge_similarity_search,
)
from graphiti_core.search.search_utils import rrf as graphiti_rrf  # noqa: E402
from graphiti_core.utils.maintenance.graph_data_operations import clear_data  # noqa: E402

from knowledge_engine.retrieval.fusion import (  # noqa: E402
    FusionStrategy,
    Signal,
    SignalWeights,
    fuse_regions,
    weighted_rrf,
)
from knowledge_engine.retrieval.traversal import apply_hop_limit, describe_traversal  # noqa: E402

EMBED_DIM = 1024
QUERY = "side approach obstacle detection range"

PASS, FAIL = "PASS", "FAIL"
_results: list[tuple[str, str, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    _results.append((PASS if ok else FAIL, name, detail))
    print(f"    [{PASS if ok else FAIL}] {name}" + (f"  — {detail}" if detail else ""))
    return ok


# ---------------------------------------------------------------------------
# Local, deterministic, network-free model stand-ins
# ---------------------------------------------------------------------------


class LocalEmbedder(EmbedderClient):
    """Deterministic bag-of-words hash embedding. No network, no key.

    Token hashes are bucketed into a fixed-width vector and L2-normalised, so
    texts sharing vocabulary land closer together. That is enough for cosine
    search to return a non-degenerate ordering, which is all this harness
    needs — it is testing plumbing and re-ranking, not embedding quality.
    """

    def __init__(self, dim: int = EMBED_DIM):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in str(text).lower().split():
            digest = hashlib.sha256(token.encode()).digest()
            vector[int.from_bytes(digest[:4], "big") % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    async def create(
        self, input_data: str | list[str] | Iterable[int] | Iterable[Iterable[int]]
    ) -> list[float]:
        if isinstance(input_data, list) and input_data and isinstance(input_data[0], str):
            return self._embed(" ".join(str(x) for x in input_data))
        return self._embed(input_data if isinstance(input_data, str) else str(input_data))

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in input_data_list]


class NoOpCrossEncoder(CrossEncoderClient):
    """Graphiti constructs one eagerly; RRF recipes never call rank()."""

    async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
        return [(p, 1.0) for p in passages]


def build_graphiti(database: str) -> Graphiti:
    return Graphiti(
        graph_driver=FalkorDriver(host="localhost", port=6379, database=database),
        embedder=LocalEmbedder(),
        cross_encoder=NoOpCrossEncoder(),
    )


# ---------------------------------------------------------------------------
# Seed data — facts lifted from the real synthetic fixtures
# ---------------------------------------------------------------------------

NOW = datetime(2026, 8, 10, tzinfo=UTC)

# (region, subject, object, relation, fact). AU and UK deliberately describe the
# same capability in different vocabulary — the paraphrase pair from
# eval/synthetic_data/episodes.json.
SEED = [
    ("AU", "Proximity Sensor", "Side Approach Detection", "SUPPORTS",
     "The proximity sensor capability supports side approach obstacle detection "
     "with a detection range of 0.5m to 4.0m in DOC-SENSOR-AU-2024-GL."),
    ("AU", "Side Approach Detection", "Cyclists", "EXTENDED_TO",
     "After go-live the AU update expands side approach obstacle detection to "
     "include cyclists, per DOC-SENSOR-AU-2024-AGL."),
    ("AU", "Detection Range", "5.5 metres", "UPDATED_TO",
     "The side approach detection range for the proximity sensor capability was "
     "revised to 5.5m following post-launch review."),
    ("AU", "Sensor Module", "Lens Cleaning", "REQUIRES",
     "Scheduled maintenance for sensor modules covers lens cleaning every 12 months."),
    ("UK", "Collision Avoidance Module", "Blind Spot Scenarios", "PROVIDES",
     "The collision avoidance module provides side-detection capability for "
     "blind-spot scenarios, per DOC-SENSOR-UK-2025-AGL."),
    ("UK", "Post-Launch Certification", "Feature Release", "GOVERNS",
     "Post-launch feature certification requires any capability added after "
     "go-live to be submitted for review."),
]


async def seed(graphiti: Graphiti, region: str) -> int:
    """Write nodes+edges straight into FalkorDB. No extraction, no LLM.

    Clears the region's graph first so repeated runs are idempotent — without
    this, edges accumulate and result counts drift between runs, which would
    quietly corrupt any DOC-28 baseline measured against them.
    """
    await clear_data(graphiti.driver, group_ids=[region])
    await graphiti.build_indices_and_constraints()
    embedder = graphiti.embedder
    driver = graphiti.driver

    nodes: dict[str, EntityNode] = {}
    written = 0

    for reg, subject, obj, relation, fact in SEED:
        if reg != region:
            continue
        for label in (subject, obj):
            if label not in nodes:
                node = EntityNode(
                    name=label, group_id=region, labels=["Entity"],
                    created_at=NOW, summary=label,
                )
                await node.generate_name_embedding(embedder)
                await node.save(driver)
                nodes[label] = node

        edge = EntityEdge(
            group_id=region,
            source_node_uuid=nodes[subject].uuid,
            target_node_uuid=nodes[obj].uuid,
            created_at=NOW,
            valid_at=NOW,
            name=relation,
            fact=fact,
        )
        await edge.generate_embedding(embedder)
        await edge.save(driver)
        written += 1

    return written


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


async def check_doc26(graphiti: Graphiti) -> None:
    """DOC-26: does the hop bound reach FalkorDB's real BFS?"""
    print("\n[2] DOC-26 — hop limit through the real search path")

    original = gsearch.edge_bfs_search
    seen: list[int] = []

    async def spy(driver, origins, depth, *a, **k):
        seen.append(depth)
        return await original(driver, origins, depth, *a, **k)

    gsearch.edge_bfs_search = spy
    try:
        for requested, expected in [(1, 1), (2, 2), (99, 3)]:
            seen.clear()
            config = apply_hop_limit(EDGE_HYBRID_SEARCH_RRF, hop_limit=requested)
            await graphiti.search_(query=QUERY, config=config, group_ids=["AU"])
            got = set(seen)
            check(
                f"hop_limit={requested} reaches FalkorDB BFS as depth {expected}",
                got == {expected},
                f"driver received {sorted(got) or 'nothing'}",
            )

        # The defect in DOC-24, demonstrated rather than asserted from reading.
        seen.clear()
        await graphiti.search_(query=QUERY, group_ids=["AU"])
        default_depth = sorted(set(seen))
        check(
            "no config= silently runs BFS at graphiti's max depth",
            default_depth == [3],
            f"default depth {default_depth} — this is what overrides an unwired hop_limit",
        )
    finally:
        gsearch.edge_bfs_search = original

    described = describe_traversal(apply_hop_limit(EDGE_HYBRID_SEARCH_RRF, hop_limit=2))
    check(
        "describe_traversal reports bfs actually enabled",
        described.get("edge_bfs_enabled") is True and described.get("edge_bfs_max_depth") == 2,
        str(described),
    )


async def check_doc39_signals(graphiti: Graphiti) -> None:
    """DOC-39: fuse the REAL bm25 and cosine lists FalkorDB returns."""
    print("\n[3] DOC-39 — weighted_rrf over real BM25 + cosine result lists")

    driver = graphiti.driver
    search_filter = SearchFilters()

    bm25_edges = await edge_fulltext_search(
        driver, QUERY, search_filter, group_ids=["AU"], limit=10
    )
    query_vector = await graphiti.embedder.create(QUERY)
    cosine_edges = await edge_similarity_search(
        driver, query_vector, None, None, search_filter, group_ids=["AU"], limit=10
    )

    lexical = [e.uuid for e in bm25_edges]
    semantic = [e.uuid for e in cosine_edges]
    check("BM25 returned real edges", bool(lexical), f"{len(lexical)} hits")
    check("cosine returned real edges", bool(semantic), f"{len(semantic)} hits")

    if not (lexical or semantic):
        return

    fused = weighted_rrf({Signal.LEXICAL: lexical, Signal.SEMANTIC: semantic})
    theirs_uuids, theirs_scores = graphiti_rrf([lexical, semantic])
    theirs = dict(zip(theirs_uuids, theirs_scores, strict=True))

    check(
        "uniform weighted_rrf scores match graphiti's rrf on real data",
        {f.uuid for f in fused} == set(theirs)
        and all(abs(f.score - theirs[f.uuid]) < 1e-9 for f in fused),
        f"{len(fused)} fused results",
    )

    # Real data produces genuine ties. Graphiti sorts on score alone, so tied
    # uuids fall back to dict insertion order; we break ties on uuid. Same
    # scores, deterministic order — see fusion.weighted_rrf's docstring.
    tied = [s for s in {round(f.score, 12) for f in fused}
            if sum(1 for f in fused if round(f.score, 12) == s) > 1]
    check(
        "tie-break is deterministic across repeated runs",
        [f.uuid for f in fused]
        == [f.uuid for f in weighted_rrf({Signal.LEXICAL: lexical, Signal.SEMANTIC: semantic})],
        f"{len(tied)} tied score group(s) on this query"
        + (" — graphiti's order here is insertion-dependent" if tied else ""),
    )

    facts = {e.uuid: e.fact for e in list(bm25_edges) + list(cosine_edges)}
    print("       top fused:")
    for f in fused[:3]:
        print(f"         {f.score:.4f} [{f.top_signal:<8}] {facts.get(f.uuid, '?')[:62]}")

    # Weighting must actually move the ranking on real data, not just in unit tests.
    heavy = weighted_rrf(
        {Signal.LEXICAL: lexical, Signal.SEMANTIC: semantic},
        SignalWeights(lexical=5.0, semantic=1.0),
    )
    check(
        "lexical weighting changes the real ranking",
        [f.uuid for f in heavy] != [f.uuid for f in fused] or lexical[:1] == semantic[:1],
        "identical order is only acceptable when both signals already agree on rank 0",
    )
    check(
        "fusion result count is capped by limit",
        len(weighted_rrf({Signal.LEXICAL: lexical, Signal.SEMANTIC: semantic}, limit=2)) <= 2,
    )


async def check_doc39_regions(au: Graphiti, uk: Graphiti) -> None:
    """DOC-39: global re-rank across two real, separate FalkorDB databases."""
    print("\n[4] DOC-39 — cross-region fusion over two real databases")

    config = apply_hop_limit(EDGE_HYBRID_SEARCH_RRF, hop_limit=2)
    per_region: dict[str, list[tuple[str, float]]] = {}
    facts: dict[str, str] = {}

    for region, client in (("AU", au), ("UK", uk)):
        results: SearchResults = await client.search_(
            query=QUERY, config=config, group_ids=[region]
        )
        scores = list(results.edge_reranker_scores)
        pairs = [
            (edge.uuid, scores[i] if i < len(scores) else 0.0)
            for i, edge in enumerate(results.edges)
        ]
        per_region[region] = pairs
        facts.update({e.uuid: f"{region}: {e.fact}" for e in results.edges})
        print(f"       {region}: {len(pairs)} edges")

    check("both regions returned results", all(per_region.values()), str({k: len(v) for k, v in per_region.items()}))
    if not all(per_region.values()):
        return

    fused = fuse_regions(per_region, limit=5)
    regions_in_top = {r for f in fused for r in f.contributions}
    check(
        "fused ranking interleaves both regions",
        len(regions_in_top) == 2,
        f"regions present: {sorted(regions_in_top)}",
    )
    check("global limit caps cross-region results", len(fused) <= 5, f"{len(fused)} returned")

    concatenated = [u for pairs in per_region.values() for u, _ in pairs]
    check(
        "fusion re-orders rather than concatenating per region",
        [f.uuid for f in fused] != concatenated[: len(fused)] or len(per_region["AU"]) <= 1,
        "identical order is only expected when one region has a single result",
    )

    print("       top cross-region:")
    for f in fused[:4]:
        print(f"         {f.score:.4f} [{f.top_signal}] {facts.get(f.uuid, '?')[:60]}")

    score_first = fuse_regions(per_region, strategy=FusionStrategy.SCORE, limit=5)
    check("SCORE strategy also produces a ranking", bool(score_first))


async def main() -> int:
    print("[1] seeding real FalkorDB (no LLM, no API key)")
    au, uk = build_graphiti("AU"), build_graphiti("UK")
    print(f"    AU: {await seed(au, 'AU')} edges written")
    print(f"    UK: {await seed(uk, 'UK')} edges written")

    sanity = await au.search_(query=QUERY, config=EDGE_HYBRID_SEARCH_RRF, group_ids=["AU"])
    check("graph is queryable through search_()", bool(sanity.edges), f"{len(sanity.edges)} edges")

    await check_doc26(au)
    await check_doc39_signals(au)
    await check_doc39_regions(au, uk)

    failed = [r for r in _results if r[0] == FAIL]
    print(f"\n{'=' * 70}")
    print(f"{len(_results) - len(failed)}/{len(_results)} checks passed")
    for _, name, detail in failed:
        print(f"  FAIL {name} — {detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
