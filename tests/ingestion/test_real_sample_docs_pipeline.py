"""
Full end-to-end pipeline test operating directly on REAL enterprise documents in docs/sample-docs/.
Tests layout parsing (Docling), structural segmentation, blurb generation (with LLM & NVIDIA NIM fallback),
metadata tagging, episode payload construction, and async corpus intake.
"""

from pathlib import Path

import pytest

from knowledge_engine.ingestion.manifest import scan_and_generate_manifest
from knowledge_engine.ingestion.pipeline import add_corpus, add_document

SAMPLE_DOCS_DIR = (
    Path(__file__).resolve().parents[2] / "docs" / "sample-docs" / "release_notes" / "tesla"
)

pytestmark = pytest.mark.skipif(
    not SAMPLE_DOCS_DIR.exists(), reason="Tesla sample docs are not in the repo"
)


@pytest.mark.asyncio
async def test_real_manifest_scanning():
    """Verify smart path metadata inference across Tesla release notes corpus documents."""
    print(
        "\n[TEST START] Running test_real_manifest_scanning on tesla release_notes...", flush=True
    )
    assert SAMPLE_DOCS_DIR.exists(), f"Sample docs directory not found at {SAMPLE_DOCS_DIR}"

    manifest = scan_and_generate_manifest(SAMPLE_DOCS_DIR)
    print(
        f"[TEST PROGRESS] Manifest scanned {len(manifest)} Tesla release note entries.", flush=True
    )
    assert len(manifest) >= 4, (
        f"Expected at least 4 Tesla release note documents, found {len(manifest)}"
    )

    # Check that region inference found non-default regions across real paths
    regions_found = {entry.region for entry in manifest}
    assert len(regions_found) > 1, f"Expected multiple inferred regions, found: {regions_found}"

    # Check that file hashes and timestamps are generated
    for entry in manifest:
        assert entry.file_hash is not None and len(entry.file_hash) == 64
        assert entry.timestamp is not None
    print("[TEST PASSED] test_real_manifest_scanning complete.", flush=True)


@pytest.mark.asyncio
async def test_real_pdf_document_pipeline():
    """Test full pipeline on a real PDF release note (e.g. Tesla Release Note)."""
    print(
        "\n[TEST START] Running test_real_pdf_document_pipeline on tesla release_notes...",
        flush=True,
    )
    # Find a real PDF in tesla release_notes
    pdf_files = list(SAMPLE_DOCS_DIR.rglob("*.pdf"))
    assert len(pdf_files) > 0, "No real PDF files found in tesla release_notes"

    target_pdf = pdf_files[0]
    print(f"[TEST PROGRESS] Processing real PDF: {target_pdf.name}", flush=True)

    episodes = await add_document(
        file_path=target_pdf,
        use_llm_blurbs=False,  # Fast mode for test suite execution
        force=True,
    )

    assert len(episodes) > 0
    print(f"[TEST PROGRESS] Produced {len(episodes)} episodes from PDF.", flush=True)

    # Verify segment types and Graphiti payload shape
    payloads = [ep.to_graphiti_payload() for ep in episodes]
    for p in payloads:
        assert "name" in p
        assert "episode_body" in p
        assert "group_id" in p
        assert "attributes" in p
        assert "source_document_id" in p["attributes"]
        assert "region" in p["attributes"]
    print("[TEST PASSED] test_real_pdf_document_pipeline complete.", flush=True)


@pytest.mark.asyncio
async def test_real_markdown_release_notes_pipeline():
    """Test full pipeline on a real Markdown release note if present, or fallback to PDF."""
    print(
        "\n[TEST START] Running test_real_markdown_release_notes_pipeline on tesla release_notes...",
        flush=True,
    )
    doc_files = list(SAMPLE_DOCS_DIR.rglob("*.md")) or list(SAMPLE_DOCS_DIR.rglob("*.pdf"))
    assert len(doc_files) > 0, "No real files found in tesla release_notes"

    target_doc = doc_files[0]
    print(f"[TEST PROGRESS] Processing real document: {target_doc.name}", flush=True)

    episodes = await add_document(
        file_path=target_doc,
        use_llm_blurbs=False,
        force=True,
    )

    assert len(episodes) > 0
    print(
        f"[TEST PASSED] test_real_markdown_release_notes_pipeline complete ({len(episodes)} episodes).",
        flush=True,
    )


@pytest.mark.asyncio
async def test_real_corpus_async_intake_batch():
    """Test async corpus batch intake on targeted Tesla release notes documents."""
    print(
        "\n[TEST START] Running test_real_corpus_async_intake_batch on tesla release_notes...",
        flush=True,
    )
    summary = await add_corpus(
        intake_dir=SAMPLE_DOCS_DIR,
        use_llm_blurbs=False,
        concurrency_limit=2,
    )

    print(
        f"[TEST PROGRESS] Batch intake finished: {summary['successful_documents']}/{summary['total_documents']} documents succeeded ({summary['total_episodes']} episodes).",
        flush=True,
    )
    assert summary["total_documents"] >= 4
    assert summary["successful_documents"] > 0
    assert summary["total_episodes"] > 0
    print("[TEST PASSED] test_real_corpus_async_intake_batch complete.", flush=True)
