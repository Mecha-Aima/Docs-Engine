import os
os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"
os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import transformers.utils.import_utils
transformers.utils.import_utils.is_torch_compilable = lambda: False

import sys
from pathlib import Path
from knowledge_engine.ingestion.parsing import DoclingParser

def batch_analyze_directory(target_dir: str = "data"):
    dir_path = Path(target_dir)
    
    if not dir_path.exists() or not dir_path.is_dir():
        print(f"Error: Directory '{target_dir}' not found.")
        return

    files_to_parse = [f for f in dir_path.iterdir() if f.is_file() and not f.name.endswith('_extracted.md')]
    
    if not files_to_parse:
        print(f"No documents found in '{target_dir}'.")
        return
        
    print(f"Found {len(files_to_parse)} files. Engaging robust batch parser engine...\n")
    
    # ocr_enabled=False → fast local test (no GPU needed, digital text only)
    # ocr_enabled=True  → full VLM/OCR pipeline (use on cloud GPU workers in production)
    parser = DoclingParser(ocr_enabled=False)
    
    output_dir = dir_path / "extracted"
    output_dir.mkdir(exist_ok=True)
    
    for i, file_path in enumerate(files_to_parse, start=1):
        print(f"\n[{i}/{len(files_to_parse)}] Processing: {file_path.name}")
        print(f"  [1/3] Feeding into Docling Engine...")
        try:
            result = parser.parse(file_path)
            
            print(f"  [2/3] Layout parsing complete. Exporting to Markdown...")
            output_path = output_dir / f"{file_path.stem}_extracted.md"
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(result.document.export_to_markdown())
                
            print(f"  [3/3] ✅ Saved: {output_path}")
            
            preview = result.document.export_to_markdown()[:300].replace('\n', ' ')
            print(f"  Preview: {preview}...")
            
        except Exception as e:
            print(f"  ❌ Failed: {e}")

    print("\n✅ All files processed!")

if __name__ == "__main__":
    target_folder = sys.argv[1] if len(sys.argv) > 1 else "data"
    batch_analyze_directory(target_folder)
