"""
eval/test_real_graph.py
========================
Real non-mock integration test script for Graphiti knowledge graph using
sample-docs (Tesla NA & EU release notes, GitLab internal handbook SOP).

Ingests real content through knowledge_engine.graph, executes hybrid RRF search,
and logs unclassified candidate types to governance_log.jsonl.
"""

import asyncio
from datetime import datetime, timezone
from pathlib import Path
import pypdf

from knowledge_engine.config import get_graphiti_client
from knowledge_engine.graph import (
    TypeReviewLog,
    build_episode_kwargs,
)

SAMPLE_DOCS = [
    {
        "path": Path("docs/sample-docs/release_notes/tesla/north america/2026.20.6.11 (FSD 14 Lite & 14.3.6) Official Tesla Release Notes - Software Updates.pdf"),
        "region": "US",
        "lifecycle_stage": "AGL",
        "doc_id": "TESLA-NA-2026-20-6",
    },
    {
        "path": Path("docs/sample-docs/release_notes/tesla/europe/2026.20.1 Official Tesla Release Notes - Software Updates.pdf"),
        "region": "EU",
        "lifecycle_stage": "GL",
        "doc_id": "TESLA-EU-2026-20-1",
    },
    {
        "path": Path("docs/sample-docs/internal_style_docs/Gitlab/escalation.md"),
        "region": "GLOBAL",
        "lifecycle_stage": "GL",
        "doc_id": "GITLAB-SOP-ESCALATION",
    },
]


def extract_doc_chunks(path: Path, max_chunk_len: int = 1200) -> list[str]:
    """Extract and split document content into readable paragraph chunks."""
    if not path.exists():
        return []

    if path.suffix.lower() == ".pdf":
        reader = pypdf.PdfReader(path)
        raw_text = "\n\n".join(page.extract_text() for page in reader.pages if page.extract_text())
    else:
        raw_text = path.read_text(encoding="utf-8")

    paragraphs = [p.strip() for p in raw_text.split("\n\n") if len(p.strip()) > 60]
    chunks: list[str] = []
    current = ""
    for p in paragraphs:
        if len(current) + len(p) < max_chunk_len:
            current += "\n\n" + p if current else p
        else:
            if current:
                chunks.append(current.strip())
            current = p
    if current:
        chunks.append(current.strip())
    return chunks


async def main() -> None:
    print("================================================================")
    print("🚀 STEP 1: Initializing Live Graphiti Engine & FalkorDB")
    print("================================================================")
    graphiti = get_graphiti_client()
    await graphiti.build_indices_and_constraints()
    print("✓ Graphiti database indices built successfully.")

    print("\n================================================================")
    print("📄 STEP 2: Ingesting Real Sample Documents via Epic 2 Mapper")
    print("================================================================")
    
    total_episodes = 0
    for item in SAMPLE_DOCS:
        doc_path = item["path"]
        if not doc_path.exists():
            print(f"⚠️  File not found: {doc_path}")
            continue

        print(f"\nProcessing File: {doc_path.name}")
        print(f"  └─ Region: {item['region']} | Lifecycle: {item['lifecycle_stage']} | Doc ID: {item['doc_id']}")
        
        chunks = extract_doc_chunks(doc_path)
        print(f"  └─ Extracted {len(chunks)} text chunks.")

        # Ingest the first 2 chunks of each document to test live extraction
        for idx, chunk in enumerate(chunks[:2]):
            metadata = {
                "source_document_id": item["doc_id"],
                "source_filename": doc_path.name,
                "region": item["region"],
                "lifecycle_stage": item["lifecycle_stage"],
                "section_path": f"Section {idx + 1}",
                "content_type": "text",
            }
            segment = {"segment_id": f"chunk_{idx + 1}"}

            episode_kwargs = build_episode_kwargs(
                segment=segment,
                metadata=metadata,
                body=chunk,
                reference_time=datetime.now(timezone.utc),
            )

            print(f"     [Episode {idx + 1}] Adding '{episode_kwargs['name']}' (group_id='{item['region']}')...")
            try:
                await graphiti.add_episode(**episode_kwargs)
                total_episodes += 1
                print(f"     └─ Successfully added to graph database.")
            except Exception as e:
                print(f"     └─ Error adding episode: {e}")

    print(f"\n✓ Ingestion complete! Total episodes ingested: {total_episodes}")

    print("\n================================================================")
    print("🔍 STEP 3: Executing Live Hybrid Search & Region Partitioning")
    print("================================================================")
    
    # Scoped Query 1: US Region (Tesla FSD Release Notes)
    query_us = "What Full Self Driving (FSD) or autopilot improvements are documented?"
    print(f"\nQuery [US Region]: '{query_us}'")
    us_results = await graphiti.search(query_us, group_id="US")
    print(f"Results Found: {len(us_results)}")
    for edge in us_results[:5]:
        print(f"  ├─ Fact: {edge.fact}")
        print(f"  └─ Valid At: {edge.valid_at} | Source Episode: {edge.episodes}")

    # Scoped Query 2: GLOBAL Region (GitLab SOP)
    query_global = "What is the escalation procedure or severity policy?"
    print(f"\nQuery [GLOBAL Region]: '{query_global}'")
    global_results = await graphiti.search(query_global, group_id="GLOBAL")
    print(f"Results Found: {len(global_results)}")
    for edge in global_results[:5]:
        print(f"  ├─ Fact: {edge.fact}")
        print(f"  └─ Valid At: {edge.valid_at} | Source Episode: {edge.episodes}")

    print("\n================================================================")
    print("📋 STEP 4: Inspecting Schema Governance Review Log")
    print("================================================================")
    review_log = TypeReviewLog()
    pending_items = review_log.list_pending()
    print(f"Pending Unclassified Schema Type Proposals: {len(pending_items)}")
    for p in pending_items:
        print(f"  ├─ Kind: {p.type_kind.upper()} | Name: {p.proposed_name} | Freq: {p.frequency}")
        print(f"  └─ Example: {p.example_text[:100]}...")


if __name__ == "__main__":
    asyncio.run(main())
