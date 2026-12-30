"""
scripts/test_tesla_pipeline.py
==============================
End-to-End Pipeline test for Tesla documents.
Ingests the Tesla documents from tests/test_docs/tesla and tests retrieval across regions.
"""

import asyncio
import os
import sys
import argparse
from pathlib import Path

# Add repo root and src/ to sys.path so imports work
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

# Prevent HuggingFace Hub WinError on Windows
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HUGGINGFACE_HUB_VERBOSITY", "error")

# Disable PyTorch compilation (Inductor) on Windows to prevent 'cl.exe not found' errors
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

# Optional: if using Gemini or Groq, patch the OpenAI client as in ingest_demo_docs.py
if os.environ.get("LLM_PROVIDER", "").lower() == "groq":
    os.environ["OPENAI_BASE_URL"] = "https://api.groq.com/openai/v1"

# Imports
import logging

# Configure logging to make the pipeline process highly transparent
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)

from knowledge_engine.config import get_graphiti_client, ensure_indices, get_settings
from knowledge_engine.ingestion.pipeline import add_corpus, add_document
from knowledge_engine.mcp.handlers import get_ingestion_status


def format_ingestion_status(status) -> str:
    """
    Render a GetIngestionStatusResponse for logging.

    get_ingestion_status() never raises -- on failure (e.g. no known_regions
    configured to search) it returns ingested=False, episode_count=0 as the
    Pydantic field defaults, which reads identically to "genuinely not
    ingested" unless `.error` is checked first. Silently trusting those
    defaults is what made ~35 already-ingested episodes look missing.
    """
    if status.error:
        return f"status check failed ({status.error.code}): {status.error.message}"
    return f"ingested={status.ingested}, episodes={status.episode_count}, regions={status.regions}"


def build_default_queries(doc_path: Path) -> dict[str, str]:
    """Generate doc-aware search questions instead of hard-coded generic ones."""
    doc_name = doc_path.stem.replace("_", " ")
    title = doc_path.name
    return {
        "na": f"What does {title} say about Tesla updates, driver assistance, or Autopilot/FSD?",
        "eu": f"What does {title} say about speed limits, active safety, or European regulations?",
        "cross": f"Are there any UI, visualization, or software update details in {title}?",
    }

async def main():
    parser = argparse.ArgumentParser(description="Test Tesla Pipeline")
    parser.add_argument("--doc", type=str, help="Path to a single document to ingest", default=None)
    parser.add_argument(
        "--force-reingest",
        action="store_true",
        help="Force ingestion even if the document is already present in FalkorDB.",
    )
    parser.add_argument("--na-query", type=str, default=None, help="Override the North America retrieval query.")
    parser.add_argument("--eu-query", type=str, default=None, help="Override the Europe retrieval query.")
    parser.add_argument("--cross-query", type=str, default=None, help="Override the cross-region retrieval query.")
    parser.add_argument("--skip-search", action="store_true", help="Only run ingestion; skip retrieval checks.")
    args, _ = parser.parse_known_args()

    print("================================================================")
    print("🚀 STEP 1: Connecting to FalkorDB and ensuring indices")
    print("================================================================")
    try:
        client = get_graphiti_client()
        await ensure_indices(client)
        settings = get_settings()
        print("✓ Graphiti database connected and indices ready.\n")
    except Exception as e:
        print(f"❌ Failed to connect or ensure indices: {e}")
        return

    print("================================================================")
    if args.doc:
        print(f"📄 STEP 2: Ingesting Single Document: {args.doc}")
    else:
        print("📄 STEP 2: Ingesting Tesla Documents via Pipeline")
    print("================================================================")
    
    if args.doc:
        doc_path = Path(args.doc)
        if not doc_path.exists():
            print(f"⚠️  Could not find document: {doc_path}")
            return
        
        # Try to infer region from the path
        region = None
        region_map = {
            "north america": "NORTH_AMERICA",
            "europe": "EUROPE",
            "global": "GLOBAL",
            "oceania": "OCEANIA"
        }
        for part in doc_path.parts:
            if part.lower() in region_map:
                region = region_map[part.lower()]
                break
                
        # get_ingestion_status needs a region list to search -- it never raises,
        # so if KNOWN_REGIONS isn't set in .env and none is passed here, it
        # silently reports ingested=False/episodes=0 with `.error` set instead,
        # which looks identical to "really not ingested". Search the region
        # this document will actually be tagged with (falling back the same
        # way add_document() does) rather than relying on global config.
        status_regions = [region] if region else (settings.known_regions or ["GLOBAL"])

        try:
            status_before = await get_ingestion_status(
                client, file_path=str(doc_path), known_regions=status_regions
            )
            print(f"  └─ Pre-ingestion status: {format_ingestion_status(status_before)}")

            episodes = await add_document(
                str(doc_path),
                graphiti_client=client,
                region=region,
                force=args.force_reingest,
            )
            print("\n✓ Ingestion Complete!")
            print(f"  └─ Successfully Processed: 1 docs")
            print(f"  └─ Failed: 0 docs")
            print(f"  └─ Total Episodes: {len(episodes) if episodes else 0}\n")

            status_after = await get_ingestion_status(
                client, file_path=str(doc_path), known_regions=status_regions
            )
            print(f"  └─ Post-ingestion status: {format_ingestion_status(status_after)}")
            if not episodes:
                print("  └─ Note: add_document returned 0 episodes because the document was already present and was skipped.")
        except Exception as e:
            import traceback
            traceback.print_exc()
            print("\n❌ Ingestion Failed!")
            print(f"  └─ Error: {e}\n")
    else:
        intake_dir = ROOT / "tests" / "test_docs" / "tesla"
        if not intake_dir.exists():
            print(f"⚠️  Could not find directory: {intake_dir}")
            return

        # add_corpus automatically recurses, extracts text, calls LLMs to extract nodes/edges,
        # and submits them to the respective regions (EUROPE, GLOBAL, NORTH_AMERICA, OCEANIA).
        # You can append force=True below if you want to skip the idempotency check and force re-ingestion.
        summary = await add_corpus(intake_dir, graphiti_client=client)
        
        print("\n✓ Ingestion Complete!")
        print(f"  └─ Successfully Processed: {summary.get('successful_documents')} docs")
        print(f"  └─ Failed: {summary.get('failed_documents')} docs")
        print(f"  └─ Total Episodes: {summary.get('total_episodes')}\n")

    if args.skip_search:
        return

    print("================================================================")
    print("🔍 STEP 3: Executing Region-Aware Hybrid Search")
    print("================================================================")

    default_queries = build_default_queries(doc_path if args.doc else intake_dir / "2026.21.100 Official Tesla Release Notes - Software Updates.pdf")

    # Query 1: Query North America Region
    query_na = args.na_query or default_queries["na"]
    print(f"\nQuery [NORTH_AMERICA Region]: '{query_na}'")
    try:
        na_results = await client.search(query_na, group_ids=["NORTH_AMERICA"])
        print(f"Results Found: {len(na_results)}")
        for edge in na_results[:3]:
            print(f"  ├─ Fact: {edge.fact}")
            print(f"  └─ Valid At: {getattr(edge, 'valid_at', 'N/A')} | Episodes: {len(getattr(edge, 'episodes', []))}")
    except Exception as e:
        print(f"Search error (NA): {e}")

    # Query 2: Query Europe Region
    query_eu = args.eu_query or default_queries["eu"]
    print(f"\nQuery [EUROPE Region]: '{query_eu}'")
    try:
        eu_results = await client.search(query_eu, group_ids=["EUROPE"])
        print(f"Results Found: {len(eu_results)}")
        for edge in eu_results[:3]:
            print(f"  ├─ Fact: {edge.fact}")
            print(f"  └─ Valid At: {getattr(edge, 'valid_at', 'N/A')} | Episodes: {len(getattr(edge, 'episodes', []))}")
    except Exception as e:
        print(f"Search error (EU): {e}")

    # Query 3: Cross-region search (Both NA and EU)
    query_cross = args.cross_query or default_queries["cross"]
    print(f"\nQuery [NORTH_AMERICA & EUROPE]: '{query_cross}'")
    try:
        cross_results = await client.search(query_cross, group_ids=["NORTH_AMERICA", "EUROPE"])
        print(f"Results Found: {len(cross_results)}")
        for edge in cross_results[:3]:
            # Print the region from which the fact originated
            region = getattr(edge, 'group_id', 'Unknown')
            print(f"  ├─ [Region: {region}] Fact: {edge.fact}")
            print(f"  └─ Valid At: {getattr(edge, 'valid_at', 'N/A')}")
    except Exception as e:
        print(f"Search error (Cross-Region): {e}")

if __name__ == '__main__':
    asyncio.run(main())
