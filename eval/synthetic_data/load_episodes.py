"""
eval/synthetic_data/load_episodes.py
=====================================
Loads synthetic episodes into Graphiti so the retrieval layer can be built
against REAL graph output instead of assumed output shapes.

Ingestion (Epic 1) is not complete, so this is the stand-in: it reuses
Epic 2's frozen episode contract (`build_episode_kwargs`) rather than
inventing a second one. Whatever this script produces is what
retrieval/ must consume.

Sources are fixture-format JSON, either a single object or a list:
  - tests/fixtures/graph/*.json        (Aimen's committed fixtures)
  - eval/synthetic_data/episodes.json  (extended synthetic set)

Usage
-----
    # everything (committed fixtures + synthetic set)
    uv run python eval/synthetic_data/load_episodes.py

    # a subset, or a single region
    uv run python eval/synthetic_data/load_episodes.py --source tests/fixtures/graph
    uv run python eval/synthetic_data/load_episodes.py --region AU

    # see what would be sent without spending LLM calls
    uv run python eval/synthetic_data/load_episodes.py --dry-run

Cost note: every episode triggers Graphiti entity/edge extraction (one LLM
call minimum) plus embeddings. Use --dry-run while iterating on the data.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from knowledge_engine.config import get_graphiti_client
from knowledge_engine.graph import build_episode_kwargs

DEFAULT_SOURCES = [
    Path("tests/fixtures/graph"),
    Path("eval/synthetic_data/episodes.json"),
]


def _iter_records(source: Path) -> list[dict[str, Any]]:
    """Read one fixture file or a directory of them into a flat record list."""
    files = sorted(source.glob("*.json")) if source.is_dir() else [source]
    records: list[dict[str, Any]] = []
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        items = payload if isinstance(payload, list) else [payload]
        for item in items:
            item.setdefault("id", path.stem)
            item["_source_file"] = str(path)
            records.append(item)
    return records


def _build_body(record: dict[str, Any]) -> str:
    """Prepend the contextual blurb to the segment text.

    This is the contextual-retrieval convention the rest of the project
    uses -- see tests/graph/test_mapper.py, which asserts on "context\\n\\nbody".
    """
    blurb = (record.get("contextual_blurb") or "").strip()
    text = (record.get("segment", {}).get("text") or "").strip()
    return f"{blurb}\n\n{text}" if blurb else text


def collect(sources: list[Path], region: str | None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for source in sources:
        if not source.exists():
            print(f"  ! skipped (not found): {source}")
            continue
        records.extend(_iter_records(source))
    if region:
        wanted = region.upper()
        records = [r for r in records if str(r["metadata"]["region"]).upper() == wanted]
    return records


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", type=Path, dest="sources")
    parser.add_argument("--region", help="load only this region code, e.g. AU")
    parser.add_argument("--dry-run", action="store_true", help="print, do not send")
    parser.add_argument(
        "--openrouter",
        action="store_true",
        help=(
            "run extraction + embeddings on OpenRouter free models instead of "
            "the OpenAI defaults config.py falls back to (needs LLM_API_KEY)"
        ),
    )
    args = parser.parse_args()

    sources = args.sources or DEFAULT_SOURCES
    records = collect(sources, args.region)
    if not records:
        print("No episodes matched. Nothing to do.")
        return

    print(f"Collected {len(records)} episode(s) from {len(sources)} source(s).\n")

    prepared: list[tuple[str, dict[str, Any]]] = []
    for record in records:
        metadata = record["metadata"]
        reference_time = datetime.fromisoformat(record["reference_time"])
        kwargs = build_episode_kwargs(
            segment=record.get("segment", {}),
            metadata=metadata,
            body=_build_body(record),
            reference_time=reference_time,
        )
        prepared.append((record["id"], kwargs))

    by_region: dict[str, int] = {}
    for _, kwargs in prepared:
        by_region[kwargs["group_id"]] = by_region.get(kwargs["group_id"], 0) + 1
    print("Episodes per group_id (each is a separate FalkorDB graph):")
    for group_id, count in sorted(by_region.items()):
        print(f"  {group_id:<8} {count}")
    print()

    if args.dry_run:
        for episode_id, kwargs in prepared:
            print(f"[{episode_id}]")
            print(f"  name         = {kwargs['name']}")
            print(f"  group_id     = {kwargs['group_id']}")
            print(f"  reference_at = {kwargs['reference_time'].isoformat()}")
            print(f"  source_desc  = {kwargs['source_description']}")
            print(f"  body[:90]    = {kwargs['episode_body'][:90]!r}...")
            print()
        print("Dry run complete. No LLM calls made, nothing written.")
        return

    if args.openrouter:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from openrouter_client import build_openrouter_graphiti

        graphiti = build_openrouter_graphiti()
        print("Using OpenRouter free models (extraction + embeddings).")
    else:
        import os
        from knowledge_engine.config import get_settings
        settings = get_settings()
        
        # Fix: Prevent Graphiti's default OpenAIClient from crashing during get_graphiti_client()
        os.environ.setdefault("OPENAI_API_KEY", settings.llm_api_key or "dummy_key")
        if settings.llm_provider == "openrouter":
            os.environ["OPENAI_BASE_URL"] = "https://openrouter.ai/api/v1"
            
        graphiti = get_graphiti_client()
        
        # Inject the right LLM client based on provider
        from graphiti_core.llm_client.config import LLMConfig
        if settings.llm_provider == "openrouter":
            from graphiti_core.llm_client.openai_client import OpenAIClient
            llm_config = LLMConfig(model=settings.llm_model)
            graphiti.llm_client = OpenAIClient(config=llm_config)
        elif settings.llm_provider == "groq":
            # We can use the OpenAIClient pointed at Groq's OpenAI-compatible endpoint
            from graphiti_core.llm_client.openai_client import OpenAIClient
            os.environ["OPENAI_BASE_URL"] = "https://api.groq.com/openai/v1"
            llm_config = LLMConfig(model=settings.llm_model)
            graphiti.llm_client = OpenAIClient(config=llm_config)
    await graphiti.build_indices_and_constraints()
    print("Indices ready. Adding episodes (each one costs an extraction call)...\n")

    succeeded, failed = 0, 0
    for _episode_id, kwargs in prepared:
        label = f"{kwargs['group_id']}/{kwargs['name']}"
        try:
            await graphiti.add_episode(**kwargs)
            succeeded += 1
            print(f"  ok    {label}")
        except Exception as exc:  # noqa: BLE001 - report and keep going
            failed += 1
            print(f"  FAIL  {label}\n          {type(exc).__name__}: {exc}")

    print(f"\nDone. {succeeded} added, {failed} failed.")
    if succeeded:
        print("Next: uv run python eval/probe_outputs.py")


if __name__ == "__main__":
    asyncio.run(main())
