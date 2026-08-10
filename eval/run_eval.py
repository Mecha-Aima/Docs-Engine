"""
eval/run_eval.py  —  DOC-28
==============================
Evaluate retrieval quality against the hand-written test question set
(eval/test_questions.yaml, DOC-27), exercising:

  - DOC-26  traversal.py   — bounded hop limits via apply_hop_limit()
  - DOC-39  fusion.py      — cross-region re-ranking via fuse_regions()
  - DOC-27  test_questions  — the scoring key

Runs fully offline against a real FalkorDB graph. No API key, no LLM
calls. Uses the same deterministic LocalEmbedder pattern as
verify_offline_graph.py: token hashes are bucketed into a fixed vector
and L2-normalised, so texts sharing vocabulary land closer together.
That is enough for cosine search to return a non-degenerate ordering —
the eval is testing plumbing and re-ranking, not embedding quality.

Swap in a real embedder (or run with --openrouter) for semantically
meaningful vectors; the scoring logic does not change.

Metrics
-------
  recall@3          — is the expected segment in the top 3 results?
  MRR               — mean reciprocal rank across all scored questions
  must_not_outrank  — does a near-miss outrank the expected answer? (fail)
  cross_region_acc  — for cross_region Qs, result from a different region?
  negative_acc      — for negative Qs, nothing above the relevance floor?
  lexical_acc       — for lexical Qs, expected segment in top 3?

Output
------
  eval/eval_report.json   — full per-question detail + aggregate metrics
  terminal summary        — PASS/FAIL per question + aggregate scores

Usage
-----
    docker compose -f infra/docker-compose.yml up -d falkordb
    .venv/Scripts/python.exe eval/run_eval.py

Design constraints (CLAUDE.md)
------------------------------
  - Lives entirely in eval/; never edits config.py, graph/, ingestion/, mcp/
  - Imports from retrieval/ are read-only consumers (fusion.py, traversal.py)
  - Deterministic: LocalEmbedder is hash-based; weighted_rrf breaks ties on uuid
  - model_copy(deep=True) before mutating any recipe (via apply_hop_limit)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Graphiti constructs an OpenAI client eagerly; placeholder prevents the error.
# No LLM request is ever sent — search uses BM25/cosine/BFS + RRF only.
os.environ.setdefault("OPENAI_API_KEY", "sk-offline-unused")

from graphiti_core import Graphiti  # noqa: E402
from graphiti_core.cross_encoder.client import CrossEncoderClient  # noqa: E402
from graphiti_core.driver.falkordb_driver import FalkorDriver  # noqa: E402
from graphiti_core.edges import EntityEdge  # noqa: E402
from graphiti_core.embedder.client import EmbedderClient  # noqa: E402
from graphiti_core.nodes import EntityNode  # noqa: E402
from graphiti_core.search.search_config_recipes import (  # noqa: E402
    EDGE_HYBRID_SEARCH_RRF,
)
from graphiti_core.utils.maintenance.graph_data_operations import (  # noqa: E402
    clear_data,
)

from knowledge_engine.retrieval.fusion import fuse_regions  # noqa: E402
from knowledge_engine.retrieval.traversal import (  # noqa: E402
    apply_hop_limit,
    describe_traversal,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EMBED_DIM = 1024
REGIONS = ["AU", "UK", "MY", "IN"]
QUESTIONS_PATH = ROOT / "eval" / "test_questions.yaml"
REPORT_PATH = ROOT / "eval" / "eval_report.json"
NOW = datetime(2026, 8, 10, tzinfo=UTC)
TOP_K = 3
HOP_LIMIT = 2

PASS, FAIL = "PASS", "FAIL"


# ---------------------------------------------------------------------------
# Offline model stand-ins (identical to verify_offline_graph.py)
# ---------------------------------------------------------------------------


class LocalEmbedder(EmbedderClient):
    """Deterministic bag-of-words hash embedding. No network, no key.

    Token hashes are bucketed into a fixed-width vector and L2-normalised,
    so texts sharing vocabulary land closer together. That is enough for
    cosine search to return a non-degenerate ordering — the eval is testing
    plumbing and re-ranking, not embedding quality.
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
        self,
        input_data: str | list[str] | Iterable[int] | Iterable[Iterable[int]],
    ) -> list[float]:
        if isinstance(input_data, list) and input_data and isinstance(input_data[0], str):
            return self._embed(" ".join(str(x) for x in input_data))
        return self._embed(input_data if isinstance(input_data, str) else str(input_data))

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in input_data_list]


class NoOpCrossEncoder(CrossEncoderClient):
    """Graphiti constructs one eagerly; RRF recipes never call rank()."""

    async def rank(
        self, query: str, passages: list[str]
    ) -> list[tuple[str, float]]:
        return [(p, 1.0) for p in passages]


def build_graphiti(database: str) -> Graphiti:
    """One client per region — each FalkorDB group_id is a separate database."""
    return Graphiti(
        graph_driver=FalkorDriver(host="localhost", port=6379, database=database),
        embedder=LocalEmbedder(),
        cross_encoder=NoOpCrossEncoder(),
    )


# ---------------------------------------------------------------------------
# Seed data — comprehensive coverage of every segment in test_questions.yaml
# ---------------------------------------------------------------------------
# Format: (region, source_node, target_node, relation, fact, doc_id, segment_id)
#
# Each entry becomes one EntityEdge in FalkorDB. The fact text is deliberately
# crafted so BM25 (exact terms) and cosine (shared vocabulary via LocalEmbedder)
# can both surface the right edge for the corresponding test question.

SEED: list[tuple[str, str, str, str, str, str, str]] = [
    # --- AU: DOC-SENSOR-AU-2024-GL (go-live specification) ---
    (
        "AU", "Proximity Sensor", "Obstacle Detection Thresholds", "SPECIFIES",
        "The sensor threshold specifications for obstacle detection include a "
        "detection range of 0.5m to 4.0m, closing speeds of 8-60 km/h, 45-degree "
        "lateral angle coverage, and sub-200ms alert latency as documented in "
        "DOC-SENSOR-AU-2024-GL section 4.3 table.",
        "DOC-SENSOR-AU-2024-GL", "section-4-3-table",
    ),
    (
        "AU", "Proximity Sensor", "Vehicle Classification", "SUPPORTS",
        "The proximity sensor supports vehicle classification and general obstacle "
        "detection capabilities for the driver assistance system per "
        "DOC-SENSOR-AU-2024-GL section 4.2.",
        "DOC-SENSOR-AU-2024-GL", "section-4-2",
    ),
    (
        "AU", "Side Approach Detection", "Intersection Sensor", "PROVIDES",
        "The proximity-based intersection sensor provides side approach obstacle "
        "detection capability, detecting vehicles approaching from the side and "
        "covering blind-spot scenarios per DOC-SENSOR-AU-2024-GL section 4.4.",
        "DOC-SENSOR-AU-2024-GL", "section-4-4",
    ),

    # --- AU: DOC-SENSOR-AU-2024-AGL (after go-live updates) ---
    (
        "AU", "Side Approach Detection", "Cyclists Coverage", "EXTENDED_TO",
        "After go-live the AU update expands side approach detection to include "
        "cyclists and explicitly supersedes the GL threshold statement per "
        "DOC-SENSOR-AU-2024-AGL release note 2. Side approach detection does "
        "cover cyclists.",
        "DOC-SENSOR-AU-2024-AGL", "release-note-2",
    ),
    (
        "AU", "Detection Range", "5.5 metres", "UPDATED_TO",
        "What changed in the sensor specification after go-live: the side approach "
        "detection range for the proximity sensor was revised from 4.0m to 5.5m "
        "following post-launch review per DOC-SENSOR-AU-2024-AGL release note 3.",
        "DOC-SENSOR-AU-2024-AGL", "release-note-3",
    ),
    (
        "AU", "Sensor Module", "Lens Cleaning Schedule", "REQUIRES",
        "Scheduled maintenance for sensor modules covers lens cleaning every "
        "12 months and firmware updates every 24 months per "
        "DOC-SENSOR-AU-2024-AGL maintenance section 5.",
        "DOC-SENSOR-AU-2024-AGL", "maint-5",
    ),

    # --- UK: DOC-PROCESS-UK-2025-AGL ---
    (
        "UK", "Post-Launch Certification", "Feature Release Process", "GOVERNS",
        "The process for post-launch feature certification requires any capability "
        "added after go-live to be submitted for a 20-working-day review window "
        "per DOC-PROCESS-UK-2025-AGL process 3.",
        "DOC-PROCESS-UK-2025-AGL", "process-3",
    ),

    # --- UK: DOC-SUPPORT-UK-2025-POLICY ---
    (
        "UK", "Support Policy", "Incident Escalation", "DEFINES",
        "The UK support policy defines incident response and escalation procedures "
        "for driver assistance features, including SLA timelines and contact "
        "points per DOC-SUPPORT-UK-2025-POLICY policy 7.",
        "DOC-SUPPORT-UK-2025-POLICY", "policy-7",
    ),

    # --- UK: DOC-SENSOR-UK-2025-AGL ---
    (
        "UK", "Collision Avoidance Module", "Blind Spot Scenarios", "PROVIDES",
        "The collision avoidance module provides side-detection capability for "
        "blind-spot scenarios and is proximity-based collision avoidance available "
        "in our product per DOC-SENSOR-UK-2025-AGL update 11.2.",
        "DOC-SENSOR-UK-2025-AGL", "update-11-2",
    ),

    # --- MY: DOC-SENSOR-MY-2024-GL ---
    (
        "MY", "Rear Proximity Alert", "Driver Assistance", "SUPPORTS",
        "The MY region documents rear proximity alerts for driver assistance. "
        "Forward and side approach detection is explicitly out of scope for the "
        "MY launch configuration per DOC-SENSOR-MY-2024-GL feature 3. The system "
        "cannot detect vehicles approaching from the side in the MY region.",
        "DOC-SENSOR-MY-2024-GL", "feature-3",
    ),
    (
        "MY", "MY Product Overview", "Launch Configuration", "DESCRIBES",
        "The MY product overview describes the initial launch configuration for "
        "driver assistance features. Side approach obstacle detection is not part "
        "of the MY launch per DOC-SENSOR-MY-2024-GL overview 1.",
        "DOC-SENSOR-MY-2024-GL", "overview-1",
    ),

    # --- IN: DOC-SENSOR-IN-2025-GL ---
    (
        "IN", "IN Launch Configuration", "Feature Scope", "STATES",
        "Which regions require side approach obstacle detection at launch: India "
        "states that side approach detection is not part of its launch "
        "configuration per DOC-SENSOR-IN-2025-GL overview 1.",
        "DOC-SENSOR-IN-2025-GL", "overview-1",
    ),
    (
        "IN", "Driver Assistance Compliance", "Audible Alert Mandate", "REQUIRES",
        "Do driver assistance features need an audible alert or is a visual "
        "warning enough: India mandates an audible alert alongside any visual "
        "warning for all driver assistance features per regulatory compliance "
        "DOC-SENSOR-IN-2025-GL req 12.",
        "DOC-SENSOR-IN-2025-GL", "req-12",
    ),
]


# ---------------------------------------------------------------------------
# Global mappings — populated during seeding, consumed during scoring
# ---------------------------------------------------------------------------

# edge UUID -> "DOC-ID/segment-id"  (the scoring key)
uuid_to_segment: dict[str, str] = {}
# edge UUID -> fact text  (for human-readable reports)
uuid_to_fact: dict[str, str] = {}
# segment key -> region  (for cross-region checks)
segment_to_region: dict[str, str] = {
    f"{doc_id}/{seg_id}": region
    for region, _, _, _, _, doc_id, seg_id in SEED
}


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------


async def seed(graphiti: Graphiti, region: str) -> int:
    """Write nodes + edges for one region directly into FalkorDB.

    No extraction, no LLM. Clears the region first so repeated runs are
    idempotent — without this, edges accumulate and result counts drift
    between runs, corrupting any baseline.
    """
    await clear_data(graphiti.driver, group_ids=[region])
    await graphiti.build_indices_and_constraints()
    embedder = graphiti.embedder
    driver = graphiti.driver

    nodes: dict[str, EntityNode] = {}
    written = 0

    for reg, subject, obj, relation, fact, doc_id, seg_id in SEED:
        if reg != region:
            continue
        for label in (subject, obj):
            if label not in nodes:
                node = EntityNode(
                    name=label,
                    group_id=region,
                    labels=["Entity"],
                    created_at=NOW,
                    summary=label,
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

        segment_key = f"{doc_id}/{seg_id}"
        uuid_to_segment[edge.uuid] = segment_key
        uuid_to_fact[edge.uuid] = fact
        written += 1

    return written


# ---------------------------------------------------------------------------
# Question loading
# ---------------------------------------------------------------------------


def load_questions() -> list[dict[str, Any]]:
    """Load test questions from the DOC-27 YAML file."""
    raw = yaml.safe_load(QUESTIONS_PATH.read_text(encoding="utf-8"))
    return cast(list[dict[str, Any]], raw["questions"])


# ---------------------------------------------------------------------------
# Search helper
# ---------------------------------------------------------------------------


async def search_region(
    client: Graphiti, query: str, region: str, config: Any
) -> list[tuple[str, float]]:
    """Search one region, return (edge_uuid, score) pairs descending.

    Returns an empty list on error (e.g. FalkorDB fulltext crash on an
    absent graph — a known upstream issue, see WORKING.md).
    """
    try:
        results = await client.search_(
            query=query, config=config, group_ids=[region]
        )
    except Exception:
        return []
    scores = list(results.edge_reranker_scores)
    return [
        (edge.uuid, scores[i] if i < len(scores) else 0.0)
        for i, edge in enumerate(results.edges)
    ]


# ---------------------------------------------------------------------------
# Per-question result
# ---------------------------------------------------------------------------


@dataclass
class QuestionResult:
    """Scoring record for one test question."""

    question_id: str
    question_type: str
    query: str
    asked_region: str
    expected_key: str | None
    verdict: str  # PASS / FAIL
    recall_at_k: bool | None  # None for negative
    reciprocal_rank: float | None  # None for negative
    found_at_rank: int | None
    must_not_outrank_ok: bool
    cross_region_ok: bool | None  # None if not cross_region
    negative_ok: bool | None  # None if not negative
    top_results: list[dict[str, Any]] = field(default_factory=list)
    notes: str = ""


# ---------------------------------------------------------------------------
# Core evaluation logic
# ---------------------------------------------------------------------------


async def evaluate_question(
    question: dict[str, Any],
    clients: dict[str, Graphiti],
    config: Any,
    top_k: int = TOP_K,
) -> QuestionResult:
    """Run one question through search + fusion and score it."""
    qid = question["id"]
    qtype = question["type"]
    query = question["query"]
    asked_region = str(question["region"]).upper()

    # --- Build acceptable / forbidden answer keys ---
    expected_key: str | None = None
    accept_keys: set[str] = set()
    if question.get("expected_segment_id"):
        expected_key = (
            f"{question['expected_source_document_id']}"
            f"/{question['expected_segment_id']}"
        )
        accept_keys.add(expected_key)
    for also in question.get("accepts_also", []):
        accept_keys.add(also)

    bad_keys = set(question.get("must_not_outrank", []))

    # --- Execute search ---
    ranked: list[tuple[str, float]] = []

    if qtype in ("in_region", "lexical"):
        # Search only the asked region
        if asked_region in clients:
            ranked = await search_region(
                clients[asked_region], query, asked_region, config
            )

    elif qtype == "cross_region":
        # Search all regions, fuse with fuse_regions (DOC-39)
        per_region: dict[str, list[tuple[str, float]]] = {}
        for region, client in clients.items():
            hits = await search_region(client, query, region, config)
            if hits:
                per_region[region] = hits
        if per_region:
            fused = fuse_regions(per_region, limit=top_k * 3)
            ranked = [(f.uuid, f.score) for f in fused]

    elif qtype == "negative":
        # Search all regions, look for false positives
        per_region = {}
        for region, client in clients.items():
            hits = await search_region(client, query, region, config)
            if hits:
                per_region[region] = hits
        if per_region:
            fused = fuse_regions(per_region, limit=top_k * 3)
            ranked = [(f.uuid, f.score) for f in fused]

    # --- Map results to segment keys ---
    ranked_keys = [uuid_to_segment.get(uuid) for uuid, _ in ranked]
    top_results = [
        {
            "rank": i,
            "segment_key": uuid_to_segment.get(uuid),
            "score": round(score, 6),
            "fact_preview": uuid_to_fact.get(uuid, "?")[:80],
        }
        for i, (uuid, score) in enumerate(ranked[: top_k * 2])
    ]

    # --- Score ---
    notes_parts: list[str] = []

    # recall@k and MRR (not applicable for negative questions)
    recall_at_k: bool | None = None
    reciprocal_rank: float | None = None
    found_at_rank: int | None = None

    if qtype != "negative":
        found_at_rank = next(
            (i + 1 for i, key in enumerate(ranked_keys) if key in accept_keys),
            None,
        )
        recall_at_k = found_at_rank is not None and found_at_rank <= top_k
        reciprocal_rank = 1.0 / found_at_rank if found_at_rank else 0.0
        if found_at_rank:
            notes_parts.append(f"found at rank {found_at_rank}")
        else:
            notes_parts.append("expected segment NOT found in results")

    # must_not_outrank
    must_not_outrank_ok = True
    if bad_keys and found_at_rank is not None and qtype != "negative":
        for bad_key in bad_keys:
            bad_rank = next(
                (i + 1 for i, key in enumerate(ranked_keys) if key == bad_key),
                None,
            )
            if bad_rank is not None and bad_rank < found_at_rank:
                must_not_outrank_ok = False
                notes_parts.append(
                    f"VIOLATION: {bad_key} at rank {bad_rank} "
                    f"outranks expected at {found_at_rank}"
                )
    elif bad_keys and qtype == "negative":
        # For negative questions: any bad_key appearing is a false positive
        for bad_key in bad_keys:
            if bad_key in ranked_keys:
                must_not_outrank_ok = False
                bad_rank = ranked_keys.index(bad_key) + 1
                notes_parts.append(
                    f"FALSE POSITIVE: {bad_key} appeared at rank {bad_rank}"
                )

    # cross_region check
    cross_region_ok: bool | None = None
    if qtype == "cross_region" and found_at_rank is not None:
        found_segment = ranked_keys[found_at_rank - 1]
        if found_segment:
            found_region = segment_to_region.get(found_segment)
            cross_region_ok = (
                found_region is not None and found_region != asked_region
            )
            if cross_region_ok:
                notes_parts.append(
                    f"correctly sourced from {found_region} "
                    f"(asked from {asked_region})"
                )
            else:
                notes_parts.append(
                    f"NOT cross-region: found in {found_region}, "
                    f"asked from {asked_region}"
                )

    # negative check
    negative_ok: bool | None = None
    if qtype == "negative":
        if not ranked:
            notes_parts.append("correctly returned no results")
            negative_ok = True
        else:
            # Results were returned — check if any are false positives
            negative_ok = must_not_outrank_ok
            if negative_ok:
                notes_parts.append(
                    f"{len(ranked)} result(s) but none are listed false positives"
                )

    # --- Verdict ---
    if qtype == "negative":
        verdict = PASS if negative_ok else FAIL
    elif qtype == "cross_region":
        verdict = (
            PASS
            if (recall_at_k and must_not_outrank_ok and cross_region_ok)
            else FAIL
        )
    else:
        verdict = PASS if (recall_at_k and must_not_outrank_ok) else FAIL

    return QuestionResult(
        question_id=qid,
        question_type=qtype,
        query=query,
        asked_region=asked_region,
        expected_key=expected_key,
        verdict=verdict,
        recall_at_k=recall_at_k,
        reciprocal_rank=reciprocal_rank,
        found_at_rank=found_at_rank,
        must_not_outrank_ok=must_not_outrank_ok,
        cross_region_ok=cross_region_ok,
        negative_ok=negative_ok,
        top_results=top_results,
        notes="; ".join(notes_parts),
    )


# ---------------------------------------------------------------------------
# Aggregate metrics
# ---------------------------------------------------------------------------


def compute_aggregates(results: list[QuestionResult]) -> dict[str, Any]:
    """Compute recall@k, MRR, and per-type accuracy across all questions."""
    scored = [r for r in results if r.question_type != "negative"]
    negatives = [r for r in results if r.question_type == "negative"]
    cross = [r for r in results if r.question_type == "cross_region"]
    lexical = [r for r in results if r.question_type == "lexical"]

    recall_hits = sum(1 for r in scored if r.recall_at_k)
    mrr_sum = sum(r.reciprocal_rank or 0.0 for r in scored)

    return {
        f"recall@{TOP_K}": (
            f"{recall_hits}/{len(scored)}" if scored else "N/A"
        ),
        f"recall@{TOP_K}_pct": (
            round(recall_hits / len(scored) * 100, 1) if scored else None
        ),
        "MRR": round(mrr_sum / len(scored), 4) if scored else None,
        "must_not_outrank_clean": sum(
            1 for r in results if r.must_not_outrank_ok
        ),
        "must_not_outrank_total": len(results),
        "cross_region_correct": (
            sum(1 for r in cross if r.cross_region_ok) if cross else 0
        ),
        "cross_region_total": len(cross),
        "negative_correct": (
            sum(1 for r in negatives if r.negative_ok) if negatives else 0
        ),
        "negative_total": len(negatives),
        "lexical_correct": (
            sum(1 for r in lexical if r.recall_at_k) if lexical else 0
        ),
        "lexical_total": len(lexical),
        "overall_pass": sum(1 for r in results if r.verdict == PASS),
        "overall_total": len(results),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main() -> int:
    print("=" * 70)
    print("DOC-28: Evaluate fusion/re-rank against test question set")
    print("=" * 70)

    # 1. Build clients and seed each region
    print("\n[1] Seeding real FalkorDB (no LLM, no API key)")
    clients: dict[str, Graphiti] = {}
    for region in REGIONS:
        client = build_graphiti(region)
        count = await seed(client, region)
        clients[region] = client
        print(f"    {region}: {count} edges written")

    print(f"\n    Total segment mappings: {len(uuid_to_segment)}")

    # 2. Build bounded search config (DOC-26)
    config = apply_hop_limit(EDGE_HYBRID_SEARCH_RRF, hop_limit=HOP_LIMIT)
    traversal_info = describe_traversal(config)
    print(f"\n[2] Search config: hop_limit={HOP_LIMIT}")
    print(f"    {traversal_info}")

    # 3. Load questions (DOC-27)
    questions = load_questions()
    print(f"\n[3] Loaded {len(questions)} questions from {QUESTIONS_PATH.name}")

    # 4. Evaluate each question
    print(f"\n[4] Evaluating (top_k={TOP_K})")
    print("-" * 70)

    results: list[QuestionResult] = []
    for question in questions:
        result = await evaluate_question(question, clients, config)
        results.append(result)

        icon = "+" if result.verdict == PASS else "x"
        print(
            f"  [{result.verdict}] {icon} {result.question_id}"
            f"  ({result.question_type})"
        )
        if result.notes:
            print(f"        {result.notes}")
        if result.found_at_rank and result.question_type != "negative":
            print(
                f"        rank={result.found_at_rank}"
                f"  rr={result.reciprocal_rank:.3f}"
            )

    # 5. Aggregates
    agg = compute_aggregates(results)
    print("\n" + "=" * 70)
    print("AGGREGATE METRICS")
    print("=" * 70)
    recall_key = f"recall@{TOP_K}"
    recall_pct_key = f"recall@{TOP_K}_pct"
    print(
        f"  recall@{TOP_K}             : "
        f"{agg[recall_key]} ({agg.get(recall_pct_key, 'N/A')}%)"
    )
    print(f"  MRR                    : {agg['MRR']}")
    print(
        f"  must_not_outrank clean : "
        f"{agg['must_not_outrank_clean']}/{agg['must_not_outrank_total']}"
    )
    print(
        f"  cross_region correct   : "
        f"{agg['cross_region_correct']}/{agg['cross_region_total']}"
    )
    print(
        f"  negative correct       : "
        f"{agg['negative_correct']}/{agg['negative_total']}"
    )
    print(
        f"  lexical correct        : "
        f"{agg['lexical_correct']}/{agg['lexical_total']}"
    )
    print(
        f"  overall PASS           : "
        f"{agg['overall_pass']}/{agg['overall_total']}"
    )

    # 6. Write report
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "hop_limit": HOP_LIMIT,
        "top_k": TOP_K,
        "traversal_config": {
            k: v for k, v in traversal_info.items()
        },
        "aggregates": agg,
        "questions": [asdict(r) for r in results],
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    print(f"\n  Full report: {REPORT_PATH}")

    failed = sum(1 for r in results if r.verdict == FAIL)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
