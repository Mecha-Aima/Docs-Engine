import sys
import tempfile
from pathlib import Path
from knowledge_engine.ingestion.manifest import scan_and_generate_manifest


def run_demo(target_dir: Path | str | None = None):
    if target_dir:
        root_path = Path(target_dir).resolve()
        print(f"--- Scanning Target Intake Root: {root_path} ---\n")
    else:
        # Create a temporary folder structure simulating landing data
        temp = tempfile.TemporaryDirectory()
        root_path = Path(temp.name)
        print(f"--- Created Temporary Intake Root: {root_path} ---\n")

        # Define mock structure
        test_files = [
            ("US", "GL", "financial_report_2026.pdf", "Sample PDF contents for US GL"),
            ("UK", "AGL", "q2_summary.csv", "Sample CSV contents for UK AGL"),
            ("MY", "GL", "data_export.json", '{"key": "value"}'),
            ("AU", "AGL", "policy_doc.txt", "Sample policy details for AU AGL")
        ]

        for region, stage, filename, content in test_files:
            folder_path = root_path / region / stage
            folder_path.mkdir(parents=True, exist_ok=True)
            file_path = folder_path / filename
            file_path.write_text(content, encoding="utf-8")
            print(f"Created sample file: {region}/{stage}/{filename}")

    print("\n--- Running Flexible Ingestion Manifest Scan ---\n")

    # Execute intake scanner on target directory
    manifest_entries = scan_and_generate_manifest(root_path)

    print(f"Successfully processed {len(manifest_entries)} document entries!\n")
    
    for i, entry in enumerate(manifest_entries[:50], 1):
        print(f"--- Entry #{i} ---")
        print(f"Region:          {entry.region}")
        print(f"Stage:           {entry.lifecycle_stage}")
        print(f"Source Path:     {entry.source_path}")
        print(f"Extra Tags:      {entry.extra}")
        print(f"SHA-256 Hash:    {entry.file_hash[:16]}...")
        
        # Test downstream Graphiti metadata conversion
        graphiti_meta = entry.to_metadata().to_graphiti_metadata()
        print(f"Graphiti Output: {graphiti_meta}\n")

    if len(manifest_entries) > 50:
        print(f"... and {len(manifest_entries) - 50} more entries.")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else None
    run_demo(target)