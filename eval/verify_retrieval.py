"""
End-to-end verification of DOC-24 (search.py) + DOC-26 (traversal.py)
against a real FalkorDB graph, using OpenRouter free models.

Loads episodes, then runs the real KnowledgeSearcher and reports what
Graphiti actually received. Load + verify live in one process so a FalkorDB
restart between steps cannot silently empty the graph underneath the test.

    .venv/Scripts/python.exe eval/verify_retrieval.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

import graphiti_core.search.search as gsearch  # noqa: E402
from graphiti_core.search.search_config_recipes import EDGE_HYBRID_SEARCH_RRF  # noqa: E402
from openrouter_client import build_openrouter_graphiti  # noqa: E402

sys.path.insert(0, str(ROOT / "eval" / "synthetic_data"))
from load_episodes import DEFAULT_SOURCES, _build_body, collect  # noqa: E402

from knowledge_engine.graph import build_episode_kwargs  # noqa: E402
from knowledge_engine.retrieval.search import KnowledgeSearcher  # noqa: E402
from knowledge_engine.retrieval.traversal import apply_hop_limit  # noqa: E402

QUERY = "sensor detection range threshold"


async def load(graphiti, region: str, limit: int) -> int:
    """Load up to `limit` episodes for one region. Returns the count added.

    Reuses `load_episodes.collect` / `_build_body` so this goes through the
    same frozen episode contract as the real loader — no duplicate parsing.
    """
    from datetime import datetime

    records = collect(list(DEFAULT_SOURCES), region)
    await graphiti.build_indices_and_constraints()

    added = 0
    for record in records[:limit]:
        kwargs = build_episode_kwargs(
            segment=record.get("segment", {}),
            metadata=record["metadata"],
            body=_build_body(record),
            reference_time=datetime.fromisoformat(record["reference_time"]),
        )
        try:
            await graphiti.add_episode(**kwargs)
            added += 1
            print(f"    ok   {kwargs['group_id']}/{kwargs['name']}")
        except Exception as exc:
            print(f"    FAIL {type(exc).__name__}: {str(exc)[:80]}")
    return added


async def main() -> int:
    graphiti = build_openrouter_graphiti()

    print("[1] loading AU episodes (OpenRouter free models)")
    added = await load(graphiti, "AU", limit=4)
    print(f"    -> {added} episodes in graph AU\n")
    if not added:
        print("    no episodes loaded (rate limit?) — cannot verify retrieval")
        return 1

    print(f"[2] DOC-24: KnowledgeSearcher.search({QUERY!r}, region='AU')")
    results = await KnowledgeSearcher(graphiti, hop_limit=2).search(QUERY, region="AU")
    print(f"    -> {len(results)} SearchResult objects")
    for r in results[:3]:
        print(f"       score={r.relevance_score:<6} region={r.region} cross={r.is_cross_region}")
        print(f"       text={r.text[:66]}")
        print(f"       doc={r.source_document_id} lifecycle={r.lifecycle_stage}")
    print()

    print("[3] DOC-26: what bfs depth does Graphiti actually receive?")
    original = gsearch.edge_bfs_search
    seen: list[int] = []

    async def spy(driver, origins, depth, *a, **k):
        seen.append(depth)
        return await original(driver, origins, depth, *a, **k)

    gsearch.edge_bfs_search = spy
    try:
        seen.clear()
        await KnowledgeSearcher(graphiti, hop_limit=2).search(QUERY, region="AU")
        as_written = list(seen)

        seen.clear()
        bounded = apply_hop_limit(EDGE_HYBRID_SEARCH_RRF, hop_limit=2)
        await graphiti.search_(query=QUERY, config=bounded, group_ids=["AU"])
        with_traversal = list(seen)
    finally:
        gsearch.edge_bfs_search = original

    print(f"    search.py as written  (hop_limit=2) -> depths {as_written}")
    print(f"    with apply_hop_limit  (hop_limit=2) -> depths {with_traversal}")
    wired = bool(with_traversal) and set(with_traversal) == {2}
    honoured = as_written == with_traversal
    print(f"    DOC-26 bound reaches Graphiti when wired : {'YES' if wired else 'NO'}")
    print(f"    DOC-24 currently honours that bound      : {'YES' if honoured else 'NO'}")
    print()

    print("[4] scoring: does the reranker separate results?")
    rrf = await graphiti.search_(
        query=QUERY, config=EDGE_HYBRID_SEARCH_RRF.model_copy(deep=True), group_ids=["AU"]
    )
    scores = [round(s, 4) for s in rrf.edge_reranker_scores]
    print(f"    RRF recipe scores      : {scores}")
    print(f"    distinct values        : {len(set(scores))} of {len(scores)}")
    print()

    print("[5] cross-region fallback: region='MY' (no MY data loaded)")
    try:
        fb = await KnowledgeSearcher(graphiti).search(QUERY, region="MY")
        flags = {r.is_cross_region for r in fb}
        print(f"    -> {len(fb)} results, is_cross_region={flags or '(none)'}")
        if fb and flags == {True}:
            print("    fallback fired and flagged correctly")
    except Exception as exc:
        print(f"    RAISED {type(exc).__name__}: {str(exc)[:120]}")
        print("    (FalkorDB segfaults on fulltext search of an absent graph —")
        print("     upstream bug, not DOC-24. See WORKING.md.)")

    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
