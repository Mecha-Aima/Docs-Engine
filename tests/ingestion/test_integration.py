import asyncio
import os

# MUST be set before Transformers/PyTorch initialize
os.environ["TORCH_COMPILE_DISABLE"] = "1"

from pathlib import Path
from knowledge_engine.ingestion.parsing import DoclingParser
from knowledge_engine.ingestion.segmentation.chunker import LayoutSegmenter
from knowledge_engine.ingestion.blurbs import BlurbGenerator
from knowledge_engine.ingestion.metadata import build_episodes, GLAGLStage

# --- Zero-Dependency .env Loader ---
env_path = Path(".env")
if env_path.exists():
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip() and not line.startswith("#"):
                key, val = line.strip().split("=", 1)
                os.environ[key.strip()] = val.strip().strip('"\'')
# -----------------------------------

async def run_full_pipeline_test():
    print("=" * 60)
    print("🚀 BOOTING UP MASTER INGESTION PIPELINE")
    print("=" * 60)
    
    # Initialize all modules perfectly
    # Turning OCR OFF completely bypasses the 20-minute PyTorch freeze!
    parser = DoclingParser(ocr_enabled=False)
    segmenter = LayoutSegmenter()
    blurb_generator = BlurbGenerator()

    # 1. Grab file
    target_file = Path("data/iOS & iPadOS 27 Beta 4 Release Notes _ Apple Developer Documentation.pdf")
    if not target_file.exists():
        print(f"Could not find {target_file}")
        return
        
    # --- PHASE 1 (DOC-7) ---
    print(f"\n[1] Running DOC-7 (DoclingParser) on {target_file.name}...")
    parse_result = parser.converter.convert(target_file)
    full_markdown_text = parse_result.document.export_to_markdown()
    print("✔ Parsing complete! Extracted rich layout and tables.")

    # --- PHASE 2 (DOC-8) ---
    print("\n[2] Running DOC-8 (LayoutSegmenter) to slice up the document...")
    segments = segmenter.segment(parse_result.document, doc_id="amazon_proxy_123")
    print(f"✔ Segmentation complete! Slipped into {len(segments)} DataClass chunks.")

    # --- PHASE 3 (DOC-9) ---
    print("\n[3] Running DOC-9 (BlurbGenerator) to blast LLM for Context Generation...")
    print("    (Triggering API Prefix Caching to save millions of tokens...)")
    
    test_segments = segments[:3]  # just doing 3 chunks so we don't spam API
    blurbs_dict = await blurb_generator.generate_blurbs(test_segments, full_markdown_text)
    
    from knowledge_engine.ingestion.metadata import GraphitiMetadata
    
    test_meta = GraphitiMetadata(
        group_id="NA",
        lifecycle_stage="GL",
        source_path=str(target_file.name),
        file_hash="dummy_hash_for_test",
        timestamp="2026-08-09T12:00:00Z"
    )
    
    episodes = build_episodes(
        test_segments, 
        metadata=test_meta,
        blurbs_by_segment_id=blurbs_dict
    )
    
    print("\n🚀 FINAL GRAPHITI EPISODE PAYLOAD:\n")
    for ep in episodes:
        print("-" * 60)
        print(f"Episode ID: {ep.episode_id}")
        payload = ep.to_graphiti_payload()
        print(f"Group/Region: {payload['group_id']}")
        print(f"Final Body:\n{payload['episode_body'][:300]}...\n")
        print("-" * 60)

if __name__ == "__main__":
    asyncio.run(run_full_pipeline_test())
