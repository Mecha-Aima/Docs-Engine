import os
import tempfile
from pathlib import Path
from src.knowledge_engine.ingestion.manifest import scan_and_generate_manifest

def run_test_on_random_data():
    # 1. Create a temporary folder structure simulating landing data
    with tempfile.TemporaryDirectory() as temp_dir:
        root_path = Path(temp_dir)
        print(f"--- Created Temporary Intake Root: {root_path} ---\n")

        # Define mock structure: {region}/{stage}/{filename}
        test_files = [
            ("US", "GL", "financial_report_2026.pdf", "Sample PDF contents for US GL"),
            ("UK", "AGL", "q2_summary.csv", "Sample CSV contents for UK AGL"),
            ("MY", "GL", "data_export.json", '{"key": "value"}'),
            ("AU", "AGL", "policy_doc.txt", "Sample policy details for AU AGL")
        ]

        # 2. Write random sample files into the temporary directory
        for region, stage, filename, content in test_files:
            folder_path = root_path / region / stage
            folder_path.mkdir(parents=True, exist_ok=True)
            
            file_path = folder_path / filename
            file_path.write_text(content, encoding="utf-8")
            print(f"Created sample file: {region}/{stage}/{filename}")

        print("\n--- Running Ingestion Manifest Scan ---\n")

        # 3. Execute your intake scanner on the temporary directory
        manifest_entries = scan_and_generate_manifest(root_path)

        # 4. Print output results
        print(f"Successfully processed {len(manifest_entries)} entries!\n")
        
        for i, entry in enumerate(manifest_entries, 1):
            print(f"--- Entry #{i} ---")
            print(f"Region:          {entry.region}")
            print(f"Stage:           {entry.lifecycle_stage}")
            print(f"Source Path:     {entry.source_path}")
            print(f"SHA-256 Hash:    {entry.file_hash}")
            print(f"Timestamp:       {entry.timestamp}")
            
            # Test downstream Graphiti metadata conversion
            graphiti_meta = entry.to_metadata().to_graphiti_metadata()
            print(f"Graphiti Output: {graphiti_meta}\n")

if __name__ == "__main__":
    run_test_on_random_data()