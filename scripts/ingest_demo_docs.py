"""
scripts/ingest_demo_docs.py
============================
Pre-demo ingestion script.

Run this ONCE before the demo to push all documents from tests/test_docs/
into the live FalkorDB container.  The Docker container must already be
running on localhost:6379.

Usage:
    python scripts/ingest_demo_docs.py [--force]

Flags:
    --force     Re-ingest even if the document was already ingested this session.

The script is idempotent by default: if you run it twice, the second run
will see the hashes in the session cache and skip re-processing.

Documents ingested:
    tests/test_docs/_index.md
    tests/test_docs/Ford-Motor-Company-Q2-2026-Press-Release.docx
    tests/test_docs/thinos_10.x_2602_2605_release_notes.pdf
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Path bootstrap — add repo root and src/ so imports work without installing.
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for p in (str(ROOT), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Load .env so all credentials are available.
from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

import os

# Prevent HuggingFace Hub WinError 1314 (symlink privilege) on Windows.
# Must be set before any huggingface_hub import (Docling pulls it in).
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HUGGINGFACE_HUB_VERBOSITY", "error")

# Fix Groq base URL (same pattern as demo/app.py).
if os.environ.get("LLM_PROVIDER", "").lower() == "groq":
    os.environ["OPENAI_BASE_URL"] = "https://api.groq.com/openai/v1"

# Patch both primary and fallback LLM clients so BlurbGenerator routes to
# Gemini's OpenAI-compatible endpoint instead of api.openai.com.
# (get_llm_client returns a raw AsyncOpenAI — it has no gemini provider path.)
from knowledge_engine import config
from openai import AsyncOpenAI

GEMINI_COMPAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

def _gemini_llm_client():
    api_key = os.environ.get("LLM_API_KEY", "")
    return AsyncOpenAI(api_key=api_key, base_url=GEMINI_COMPAT_URL)

def _gemini_fallback_llm_client():
    api_key = os.environ.get("FALLBACK_API_KEY") or os.environ.get("LLM_API_KEY", "")
    return AsyncOpenAI(api_key=api_key, base_url=GEMINI_COMPAT_URL)

config.get_llm_client = _gemini_llm_client
config.get_fallback_llm_client = _gemini_fallback_llm_client

# ---------------------------------------------------------------------------
# Real imports (after path/env bootstrap).
# ---------------------------------------------------------------------------
from knowledge_engine.config import ensure_indices, get_graphiti_client
from knowledge_engine.ingestion.pipeline import add_document

# ---------------------------------------------------------------------------
# Documents to ingest.
# ---------------------------------------------------------------------------
TEST_DOCS_DIR = ROOT / "tests" / "test_docs"

SUPPORTED_EXTENSIONS = {".md", ".pdf", ".docx", ".txt"}

DOCS = sorted(
    p for p in TEST_DOCS_DIR.iterdir()
    if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
)


# ---------------------------------------------------------------------------
# Main coroutine.
# ---------------------------------------------------------------------------

async def main(force: bool = False, use_llm_blurbs: bool = True) -> None:
    print("=" * 60)
    print("  Knowledge Engine - Demo Pre-ingestion Script")
    print("=" * 60)
    print(f"\nRepository root : {ROOT}")
    print(f"Test docs dir   : {TEST_DOCS_DIR}")
    print(f"Documents found : {len(DOCS)}")
    for doc in DOCS:
        print(f"  - {doc.name}")
    print()

    if not DOCS:
        print("[ERROR] No documents found in tests/test_docs/. Aborting.")
        sys.exit(1)

    # Build the real Graphiti client (connects to FalkorDB on localhost:6379).
    print("[Setup] Connecting to FalkorDB ...")
    try:
        client = get_graphiti_client()
    except Exception as e:
        print(f"[ERROR] Could not build Graphiti client: {e}")
        print("        Make sure FalkorDB is running: docker run -p 6379:6379 falkordb/falkordb:latest")
        sys.exit(1)

    # Ensure indices exist (BM25 full-text index required for search).
    print("[Setup] Building indices and constraints ...")
    try:
        await ensure_indices(client)
        print("[Setup] Indices ready.\n")
    except Exception as e:
        print(f"[WARN]  Could not build indices: {e}")
        print("        Continuing - indices may already exist.\n")

    # ---------------------------------------------------------------------------
    # Ingest each document sequentially (avoid parallel rate-limit hammering).
    # ---------------------------------------------------------------------------
    results: list[dict] = []
    total_start = time.monotonic()

    for i, doc_path in enumerate(DOCS, start=1):
        print(f"[{i}/{len(DOCS)}] Ingesting: {doc_path.name}")
        doc_start = time.monotonic()
        try:
            episodes = await add_document(
                file_path=doc_path,
                graphiti_client=client,
                force=force,
                region="GLOBAL",  # Demo region - all docs go into GLOBAL group
                use_llm_blurbs=use_llm_blurbs,
            )
            elapsed = time.monotonic() - doc_start
            if episodes:
                print(f"       OK - {len(episodes)} episodes added  ({elapsed:.1f}s)")
                results.append({"file": doc_path.name, "status": "success", "episodes": len(episodes)})
            else:
                print(f"       Skipped (already ingested or no extractable segments)  ({elapsed:.1f}s)")
                results.append({"file": doc_path.name, "status": "skipped", "episodes": 0})
        except Exception as e:
            elapsed = time.monotonic() - doc_start
            print(f"       FAILED: {e}  ({elapsed:.1f}s)")
            results.append({"file": doc_path.name, "status": "error", "episodes": 0, "error": str(e)})
        print()

    # ---------------------------------------------------------------------------
    # Summary.
    # ---------------------------------------------------------------------------
    total_elapsed = time.monotonic() - total_start
    success = [r for r in results if r["status"] == "success"]
    skipped = [r for r in results if r["status"] == "skipped"]
    failed  = [r for r in results if r["status"] == "error"]
    total_episodes = sum(r["episodes"] for r in results)

    print("=" * 60)
    print("  Ingestion Summary")
    print("=" * 60)
    print(f"  Documents  : {len(DOCS)} total")
    print(f"  Ingested   : {len(success)}")
    print(f"  Skipped    : {len(skipped)} (already in graph)")
    print(f"  Failed     : {len(failed)}")
    print(f"  Episodes   : {total_episodes} added to graph")
    print(f"  Total time : {total_elapsed:.1f}s")
    print()

    if failed:
        print("[WARN] Some documents failed to ingest:")
        for r in failed:
            print(f"       - {r['file']}: {r.get('error', 'unknown error')}")
        print()

    if not failed:
        print("[OK] Graph is ready for the demo!")
        print("     Start the demo server with: python demo/app.py")
    else:
        print("[WARN] Graph may be incomplete. Check errors above.")

    print()


# ---------------------------------------------------------------------------
# Entry point.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    force = "--force" in sys.argv
    no_blurbs = "--no-blurbs" in sys.argv
    if force:
        print("[Info] --force flag set: will re-ingest all documents even if already ingested.\n")
    if no_blurbs:
        print("[Info] --no-blurbs flag set: skipping LLM blurb generation (uses structural heuristics).\n")
    asyncio.run(main(force=force, use_llm_blurbs=not no_blurbs))
