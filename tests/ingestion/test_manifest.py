import pytest
from pathlib import Path
from knowledge_engine.ingestion.manifest import (
    ManifestEntry,
    scan_and_generate_manifest,
    calculate_sha256,
    infer_metadata_from_path,
)

def test_manifest_entry_defaults():
    entry = ManifestEntry(
        source_path="/path/to/doc.pdf",
        file_hash="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        timestamp="2026-08-09T12:00:00Z"
    )
    assert entry.region == "GLOBAL"
    assert entry.lifecycle_stage == "FINAL"
    assert entry.extra == {}

def test_manifest_entry_custom_fields():
    entry = ManifestEntry(
        source_path="/path/to/doc.pdf",
        region="AU",
        lifecycle_stage="AGL",
        file_hash="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        timestamp="2026-08-09T12:00:00Z",
        extra={"vendor": "Tesla", "year": "2024"}
    )
    assert entry.region == "AU"
    assert entry.lifecycle_stage == "AGL"
    assert entry.extra["vendor"] == "Tesla"

def test_smart_path_metadata_inference(tmp_path):
    intake_dir = tmp_path / "corpus"
    
    # 1. Tesla North America release note
    file1 = intake_dir / "release_notes" / "tesla" / "north america" / "release_note.pdf"
    file1.parent.mkdir(parents=True)
    file1.write_text("dummy")
    
    inferred1 = infer_metadata_from_path(file1, intake_dir)
    assert inferred1["region"] == "NORTH_AMERICA"
    
    # 2. Microsoft Annual Report 2024
    file2 = intake_dir / "annual reports" / "Microsoft" / "2024" / "report.pdf"
    file2.parent.mkdir(parents=True)
    file2.write_text("dummy")
    
    inferred2 = infer_metadata_from_path(file2, intake_dir)
    assert inferred2["region"] == "GLOBAL"
    assert inferred2["extra"].get("year") == "2024"

def test_scan_and_generate_manifest_flexible_structure(tmp_path):
    # Setup mixed enterprise directory layout (flat, 1-level, deep nested)
    (tmp_path / "flat_doc.md").write_text("Flat doc content")

    manuals = tmp_path / "product_specs_manuals" / "Lenovo"
    manuals.mkdir(parents=True)
    (manuals / "thinkpad manual.pdf").write_text("ThinkPad manual content")

    rel_notes = tmp_path / "release_notes" / "Apple"
    rel_notes.mkdir(parents=True)
    (rel_notes / "iOS 26.4 Release Notes.pdf").write_text("Release notes")

    # Scan entire directory
    entries = scan_and_generate_manifest(tmp_path)
    assert len(entries) == 3

    paths = [e.source_path for e in entries]
    assert any("flat_doc.md" in p for p in paths)
    assert any("thinkpad manual.pdf" in p for p in paths)
    assert any("iOS 26.4 Release Notes.pdf" in p for p in paths)

def test_serialization_and_metadata_interop():
    entry = ManifestEntry(
        source_path="/path/to/doc.pdf",
        region="AU",
        lifecycle_stage="AGL",
        file_hash="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        timestamp="2026-08-09T12:00:00Z",
        extra={"category": "product_specs"}
    )

    metadata = entry.to_metadata()
    assert metadata.group_id == "AU"
    assert metadata.lifecycle_stage == "AGL"
    assert metadata.source_path == "/path/to/doc.pdf"

    export = metadata.to_graphiti_metadata()
    assert export["group_id"] == "AU"
    assert export["lifecycle_stage"] == "AGL"
