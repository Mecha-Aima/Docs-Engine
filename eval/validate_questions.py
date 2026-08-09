"""
eval/validate_questions.py  —  DOC-27

Checks `eval/test_questions.yaml` against the actual synthetic corpus.

A question set is only useful if its answer key is real. The previous draft
pointed at `DOC-SENSOR-AU-2024-GL-v2`, a document that exists in no fixture,
so that question could never have passed and nothing caught it. This script
makes the answer key falsifiable: every document/segment reference must
resolve to a real ingested segment, and the region metadata must agree with
how each question is typed.

Deliberately depends on nothing but the fixtures and PyYAML — no FalkorDB, no
API key, no retrieval module — so it stays runnable regardless of what else
in Epic 3 is finished.

    .venv/Scripts/python.exe eval/validate_questions.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "eval" / "test_questions.yaml"
SOURCES = [ROOT / "tests" / "fixtures" / "graph", ROOT / "eval" / "synthetic_data" / "episodes.json"]

REF_FIELDS = ("must_not_outrank", "accepts_also")
VALID_TYPES = {"in_region", "cross_region", "negative", "lexical"}


def load_corpus() -> dict[str, str]:
    """Map "<source_document_id>/<segment_id>" -> region, over every fixture.

    That key mirrors Epic 2's frozen episode name (`graph/mapper.py` builds
    `f"{source_document_id}:{segment_id}"`), so anything scored against this
    file can be traced back to exactly one episode.
    """
    corpus: dict[str, str] = {}
    for source in SOURCES:
        files = sorted(source.glob("*.json")) if source.is_dir() else [source]
        for path in files:
            payload = json.loads(path.read_text(encoding="utf-8"))
            for item in payload if isinstance(payload, list) else [payload]:
                metadata = item["metadata"]
                segment = item.get("segment", {})
                key = f"{metadata['source_document_id']}/{segment['segment_id']}"
                corpus[key] = str(metadata["region"]).upper()
    return corpus


def validate() -> list[str]:
    corpus = load_corpus()
    questions = yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))["questions"]
    problems: list[str] = []

    def bad(qid: str, message: str) -> None:
        problems.append(f"{qid}: {message}")

    seen_ids: set[str] = set()
    for question in questions:
        qid = question.get("id", "<no id>")
        if qid in seen_ids:
            bad(qid, "duplicate question id")
        seen_ids.add(qid)

        qtype = question.get("type")
        if qtype not in VALID_TYPES:
            bad(qid, f"unknown type {qtype!r}, expected one of {sorted(VALID_TYPES)}")

        # Every reference must name a segment that was actually ingested.
        references = [(field, ref) for field in REF_FIELDS for ref in (question.get(field) or [])]
        expected_key = None
        if question.get("expected_segment_id"):
            expected_key = (
                f"{question['expected_source_document_id']}/{question['expected_segment_id']}"
            )
            references.append(("expected", expected_key))
        for field, ref in references:
            if ref not in corpus:
                bad(qid, f"{field} -> {ref} is not in the corpus")

        if qtype == "negative":
            if expected_key:
                bad(qid, "a negative question must not carry an expected segment")
            if question.get("expected_answer_region") is not None:
                bad(qid, "a negative question must have expected_answer_region: null")
            continue

        if not expected_key:
            bad(qid, f"type {qtype} needs an expected segment to be scoreable")
            continue
        if expected_key not in corpus:
            continue  # already reported; region checks below would be noise

        answer_region = corpus[expected_key]
        asked_region = str(question["region"]).upper()
        declared = question.get("expected_answer_region")

        # The declared region and the fixture's own metadata must agree, or the
        # answer key silently disagrees with the graph it is scored against.
        if declared and str(declared).upper() != answer_region:
            bad(qid, f"expected_answer_region={declared} but {expected_key} lives in {answer_region}")

        # The type is a claim about region relationships, so check it holds.
        if qtype == "cross_region" and answer_region == asked_region:
            bad(qid, "typed cross_region but the answer is in the asking region")
        if qtype != "cross_region" and answer_region != asked_region:
            bad(qid, f"typed {qtype} but the answer is in {answer_region}, asker in {asked_region}")

    return problems


def main() -> int:
    corpus = load_corpus()
    questions = yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))["questions"]
    problems = validate()

    referenced = {
        f"{q['expected_source_document_id']}/{q['expected_segment_id']}"
        for q in questions
        if q.get("expected_segment_id")
    }
    referenced |= {ref for q in questions for f in REF_FIELDS for ref in (q.get(f) or [])}

    print(f"{len(questions)} questions against {len(corpus)} corpus segments")
    print(f"  by type   : {dict(Counter(q['type'] for q in questions))}")
    print(f"  asked from: {dict(Counter(q['region'] for q in questions))}")
    print(f"  answers in: {dict(Counter(corpus[r] for r in referenced))}")

    untouched = sorted(set(corpus) - referenced)
    if untouched:
        # Not a failure — coverage is a judgement call, but it should be visible
        # rather than assumed.
        print(f"  {len(untouched)} segment(s) no question touches:")
        for key in untouched:
            print(f"      {corpus[key]}  {key}")

    if problems:
        print(f"\n{len(problems)} problem(s):")
        for problem in problems:
            print(f"  {problem}")
        return 1

    print("\nOK — every reference resolves and every type is consistent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
