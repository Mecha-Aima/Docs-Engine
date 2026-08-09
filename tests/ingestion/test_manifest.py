import json
import pytest
from pathlib import Path
from src.knowledge_engine.ingestion.manifest import (
    ManifestEntry,
    scan_and_generate_manifest,
    calculate_sha256
)

def test_manifest_entry_validation():
    # Valid manifest entry
    entry = ManifestEntry(
        source_path="/path/to/doc.pdf",
        region="US",
        lifecycle_stage="GL",
        file_hash="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        timestamp="2026-08-09T12:00:00Z"
    )
    assert entry.region == "US"
    assert entry.lifecycle_stage == "GL"

    # Invalid region
    with pytest.raises(ValueError, match="Invalid region"):
        ManifestEntry(
            source_path="/path/to/doc.pdf",
            region="FR",
            lifecycle_stage="GL",
            file_hash="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            timestamp="2026-08-09T12:00:00Z"
        )

    # Invalid lifecycle_stage
    with pytest.raises(ValueError):
        ManifestEntry(
            source_path="/path/to/doc.pdf",
            region="US",
            lifecycle_stage="Draft", # type: ignore
            file_hash="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            timestamp="2026-08-09T12:00:00Z"
        )

def test_scan_and_generate_manifest(tmp_path):
    # Set up valid structure
    # data/intake/{region}/{lifecycle_stage}/
    us_gl = tmp_path / "US" / "GL"
    us_gl.mkdir(parents=True)
    file1 = us_gl / "doc1.txt"
    file1.write_text("Hello US GL")

    uk_agl = tmp_path / "UK" / "AGL"
    uk_agl.mkdir(parents=True)
    file2 = uk_agl / "doc2.txt"
    file2.write_text("Hello UK AGL")

    # Scan
    entries = scan_and_generate_manifest(tmp_path)
    assert len(entries) == 2

    # Map by region for assertion
    entries_by_region = {e.region: e for e in entries}
    assert "US" in entries_by_region
    assert "UK" in entries_by_region

    us_entry = entries_by_region["US"]
    assert us_entry.lifecycle_stage == "GL"
    assert us_entry.file_hash == calculate_sha256(file1)
    assert us_entry.source_path.endswith("US/GL/doc1.txt")

    uk_entry = entries_by_region["UK"]
    assert uk_entry.lifecycle_stage == "AGL"
    assert uk_entry.file_hash == calculate_sha256(file2)
    assert uk_entry.source_path.endswith("UK/AGL/doc2.txt")

def test_invalid_folder_organization(tmp_path):
    # Set up invalid region directory
    invalid_dir = tmp_path / "FR" / "GL"
    invalid_dir.mkdir(parents=True)
    file = invalid_dir / "doc.txt"
    file.write_text("Hello invalid region")

    with pytest.raises(ValueError, match="Invalid directory organization"):
        scan_and_generate_manifest(tmp_path)

def test_serialization_and_metadata_interop():
    entry = ManifestEntry(
        source_path="/path/to/doc.pdf",
        region="AU",
        lifecycle_stage="AGL",
        file_hash="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        timestamp="2026-08-09T12:00:00Z"
    )

    # Test serialization to json dict
    serialized = entry.model_dump()
    assert serialized["region"] == "AU"
    assert serialized["lifecycle_stage"] == "AGL"

    # Test mapping to GraphitiMetadata
    metadata = entry.to_metadata()
    assert metadata.group_id == "AU"
    assert metadata.lifecycle_stage == "AGL"
    assert metadata.source_path == "/path/to/doc.pdf"

    # Test Graphiti metadata export format
    graphiti_export = metadata.to_graphiti_metadata()
    assert graphiti_export["group_id"] == "AU"
    assert graphiti_export["lifecycle_stage"] == "AGL"
