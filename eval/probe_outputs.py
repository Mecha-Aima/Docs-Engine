"""
eval/probe_outputs.py
======================
Observes what the knowledge graph ACTUALLY returns, so retrieval/ can be
designed against real output rather than an assumed shape.

Run this after eval/synthetic_data/load_episodes.py. It answers the
questions that decide the SearchResult dataclass and the DOC-24 wrapper:

  1. What fields come back populated on an EntityEdge?
  2. Does `attributes` carry the custom edge properties from
     graph/schema/edges.py (source_document_id, evidence, confidence,
     section_path, page_range)? -> decides how much parsing DOC-24 needs.
  3. Is lifecycle_stage reachable from a search result, or only via
     the episode / source_description?
  4. Does search() with NO group_ids find anything on FalkorDB, where each
     group_id is a separate graph? (Tests the silent-empty-result trap.)
  5. Does multi-region fan-out via group_ids=[...] work and merge?
  6. Do search_() reranker scores come back aligned with edges?
  7. Did the GL->AGL contradiction close the older edge's validity window?

Writes eval/probe_report.json for the team, and prints a readable summary.

Usage
-----
    uv run python eval/probe_outputs.py
    uv run python eval/probe_outputs.py --regions AU,MY,UK,IN
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from knowledge_engine.config import get_graphiti_client, get_settings

REPORT_PATH = Path("eval/probe_report.json")

PROBES: list[dict[str, Any]] = [
    {
        "id": "P1_in_region_thresholds",
        "query": "What are the sensor threshold specifications for obstacle detection?",
        "regions": ["AU"],
        "asks": "Q001 in-region. Should surface the AU GL threshold table.",
    },
    {
        "id": "P2_lexical_document_id",
        "query": "DOC-SENSOR-AU-2024-GL",
        "regions": ["AU"],
        "asks": "Q007 lexical/BM25 on a document code. Weak for embeddings by design.",
    },
    {
        "id": "P3_cross_region_side_detection",
        "query": "Can the system detect vehicles approaching from the side?",
        "regions": ["MY"],
        "asks": "Q003 step 1: asked from MY, which does NOT document this. Expect thin/no hits.",
    },
    {
        "id": "P4_cross_region_fanout",
        "query": "Can the system detect vehicles approaching from the side?",
        "regions": None,  # filled with all known regions at runtime
        "asks": "Q003 step 2: fan out across regions. AU/UK should answer.",
    },
    {
        "id": "P5_paraphrase_bridge",
        "query": "Is proximity-based collision avoidance available in our product?",
        "regions": None,
        "asks": "Q004 semantic paraphrase across regions ('intersection sensor' vs 'collision avoidance module').",
    },
    {
        "id": "P6_temporal_supersession",
        "query": "What changed in the sensor detection range after go-live?",
        "regions": ["AU"],
        "asks": "Q005 GL->AGL. Look for a closed invalid_at/expired_at on the superseded 4.0m fact.",
    },
    {
        "id": "P7_negative_control",
        "query": "What is the battery replacement schedule for sensor modules?",
        "regions": None,
        "asks": "Q006 negative. Should find nothing confident; the maintenance episode is a deliberate near-miss.",
    },
    {
        "id": "P8_no_group_ids",
        "query": "What are the sensor threshold specifications for obstacle detection?",
        "regions": [],  # deliberately empty -> no group_ids passed at all
        "asks": "Trap check: on FalkorDB, does an unscoped search silently return []?",
    },
]


def _edge_snapshot(edge: Any) -> dict[str, Any]:
    """Capture every field we might want on SearchResult, as it really is."""
    return {
        "fact": getattr(edge, "fact", None),
        "name": getattr(edge, "name", None),
        "group_id": getattr(edge, "group_id", None),
        "uuid": getattr(edge, "uuid", None),
        "source_node_uuid": getattr(edge, "source_node_uuid", None),
        "target_node_uuid": getattr(edge, "target_node_uuid", None),
        "episodes": getattr(edge, "episodes", None),
        "valid_at": str(getattr(edge, "valid_at", None)),
        "invalid_at": str(getattr(edge, "invalid_at", None)),
        "expired_at": str(getattr(edge, "expired_at", None)),
        "reference_time": str(getattr(edge, "reference_time", None)),
        "attributes": getattr(edge, "attributes", {}) or {},
        "attribute_keys": sorted((getattr(edge, "attributes", {}) or {}).keys()),
    }


async def run_probe(graphiti: Any, probe: dict[str, Any], all_regions: list[str]) -> dict[str, Any]:
    regions = probe["regions"]
    if regions is None:
        regions = all_regions
    scoped = list(regions) if regions else None

    header = f"[{probe['id']}]  group_ids={scoped}"
    print("\n" + "=" * 78)
    print(header)
    print(f"  query : {probe['query']}")
    print(f"  asks  : {probe['asks']}")
    print("-" * 78)

    record: dict[str, Any] = {
        "id": probe["id"],
        "query": probe["query"],
        "group_ids": scoped,
        "asks": probe["asks"],
    }

    # --- basic search(): returns list[EntityEdge], no scores -----------------
    try:
        kwargs = {"group_ids": scoped} if scoped else {}
        edges = await graphiti.search(probe["query"], **kwargs)
        record["search_result_type"] = type(edges).__name__
        record["search_count"] = len(edges)
        record["search_edges"] = [_edge_snapshot(e) for e in edges[:5]]
        print(f"  search()  -> {type(edges).__name__}, {len(edges)} edge(s)")
        for edge in edges[:5]:
            snap = _edge_snapshot(edge)
            print(f"    - [{snap['group_id']}] {snap['name']}: {str(snap['fact'])[:100]}")
            print(f"        valid_at={snap['valid_at']}  invalid_at={snap['invalid_at']}")
            if snap["attribute_keys"]:
                print(f"        attributes: {snap['attribute_keys']}")
            else:
                print("        attributes: (empty)")
    except Exception as exc:  # noqa: BLE001
        record["search_error"] = f"{type(exc).__name__}: {exc}"
        print(f"  search()  -> ERROR {type(exc).__name__}: {exc}")

    # --- search_(): returns SearchResults with reranker scores ---------------
    try:
        from graphiti_core.search.search_config_recipes import (
            COMBINED_HYBRID_SEARCH_RRF,
        )

        config = COMBINED_HYBRID_SEARCH_RRF.model_copy(deep=True)
        config.limit = 5
        results = await graphiti.search_(probe["query"], config=config, group_ids=scoped)
        record["search_underscore"] = {
            "type": type(results).__name__,
            "edges": len(results.edges),
            "nodes": len(results.nodes),
            "edge_reranker_scores": list(results.edge_reranker_scores)[:5],
            "node_names": [getattr(n, "name", None) for n in results.nodes[:5]],
            "node_labels": [getattr(n, "labels", None) for n in results.nodes[:5]],
            "node_attribute_keys": [
                sorted((getattr(n, "attributes", {}) or {}).keys()) for n in results.nodes[:5]
            ],
        }
        print(
            f"  search_() -> {len(results.edges)} edge(s), {len(results.nodes)} node(s), "
            f"scores={[round(s, 4) for s in list(results.edge_reranker_scores)[:5]]}"
        )
        for node in results.nodes[:5]:
            print(f"    * node {getattr(node, 'name', None)} labels={getattr(node, 'labels', None)}")
    except Exception as exc:  # noqa: BLE001
        record["search_underscore_error"] = f"{type(exc).__name__}: {exc}"
        print(f"  search_() -> ERROR {type(exc).__name__}: {exc}")

    return record


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regions", help="comma-separated override, e.g. AU,MY,UK,IN")
    args = parser.parse_args()

    if args.regions:
        all_regions = [r.strip().upper() for r in args.regions.split(",") if r.strip()]
    else:
        known = get_settings().known_regions
        all_regions = list(known) if isinstance(known, list) else [known]

    print("Probing graph output shapes")
    print(f"  known regions: {all_regions}")

    graphiti = get_graphiti_client()

    findings = []
    for probe in PROBES:
        findings.append(await run_probe(graphiti, probe, all_regions))

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps({"regions": all_regions, "probes": findings}, indent=2, default=str),
        encoding="utf-8",
    )

    print("\n" + "=" * 78)
    print("SUMMARY — the decisions this run should settle")
    print("=" * 78)

    populated: set[str] = set()
    for finding in findings:
        for edge in finding.get("search_edges", []):
            populated.update(edge["attribute_keys"])
    print(f"  attribute keys ever seen on an edge : {sorted(populated) or '(none)'}")
    print("    -> if empty, DOC-24 parses provenance out of source_description")
    print("    -> if populated, DOC-24 reads them straight off edge.attributes")

    unscoped = next((f for f in findings if f["id"] == "P8_no_group_ids"), None)
    if unscoped is not None:
        count = unscoped.get("search_count")
        print(f"  unscoped search() hit count          : {count}")
        print("    -> 0 confirms every search MUST pass group_ids explicitly")

    fanout = next((f for f in findings if f["id"] == "P4_cross_region_fanout"), None)
    single = next((f for f in findings if f["id"] == "P3_cross_region_side_detection"), None)
    if fanout is not None and single is not None:
        print(
            f"  MY-only hits={single.get('search_count')} vs fan-out hits={fanout.get('search_count')}"
        )
        print("    -> fan-out > single is the cross-region behaviour DOC-23 needs")

    print(f"\nFull detail written to {REPORT_PATH}")
    print("Bring this file to the DOC-24 interface discussion.")


if __name__ == "__main__":
    asyncio.run(main())
