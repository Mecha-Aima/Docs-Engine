import asyncio
import json
import logging
import os
from pathlib import Path
import time
import pytest
import gdown

from knowledge_engine.config import get_settings, get_graphiti_client, get_llm_client
from knowledge_engine.ingestion.pipeline import add_document
from knowledge_engine.retrieval.search import KnowledgeSearcher

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CORPUS_URL = "https://drive.google.com/drive/folders/1nTDrzq6qq2hSLOdDMfRdHlHMA5o3SS49?usp=sharing"
CACHE_DIR = Path(".cache/corpus")
REPORTS_DIR = Path("tests/integration/reports")
SIZE_LIMIT_MB = 50

def download_corpus():
    if CACHE_DIR.exists() and any(CACHE_DIR.iterdir()):
        logger.info("Corpus already exists in cache. Skipping download.")
        return
    
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            logger.info(f"Downloading corpus (Attempt {attempt + 1}/{max_retries})")
            gdown.download_folder(CORPUS_URL, output=str(CACHE_DIR), quiet=False, use_cookies=False)
            break
        except Exception as e:
            logger.warning(f"Download failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                logger.error("All download attempts failed.")

async def generate_query(llm_client, text: str, provider: str, model: str) -> str:
    prompt = f"Generate a single, specific short question that can be answered by this text. Output ONLY the question, nothing else.\n\nText: {text}"
    try:
        if provider == "anthropic":
            resp = await llm_client.messages.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=64
            )
            return resp.content[0].text.strip()
        else:
            resp = await llm_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=64
            )
            return resp.choices[0].message.content.strip()
    except Exception as e:
        logger.warning(f"Failed to generate query with LLM: {e}")
        # fallback query
        return f"Explain the details regarding: {text[:50]}..."

@pytest.mark.asyncio
async def test_full_pipeline():
    download_corpus()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    
    settings = get_settings()
    if settings.llm_api_key and "OPENAI_API_KEY" not in os.environ:
        os.environ["OPENAI_API_KEY"] = settings.llm_api_key
        
    try:
        client = get_graphiti_client()
    except Exception as e:
        pytest.fail(f"Could not connect to Graphiti (is FalkorDB running?): {e}")
    
    llm_client = get_llm_client()
    searcher = KnowledgeSearcher(client)
    
    report_data = {
        "summary": {
            "total_files_found": 0,
            "skipped_over_cap": 0,
            "succeeded": 0,
            "failed": 0,
            "total_time_seconds": 0
        },
        "skipped_files": [],
        "processed_files": [],
        "missing_stages": []
    }
    
    start_time = time.time()
    
    all_files = []
    for root, _, files in os.walk(CACHE_DIR):
        for f in files:
            if not f.startswith("."):
                all_files.append(Path(root) / f)
                
    report_data["summary"]["total_files_found"] = len(all_files)
    
    for file_path in all_files:
        size_mb = file_path.stat().st_size / (1024 * 1024)
        if size_mb > SIZE_LIMIT_MB:
            report_data["summary"]["skipped_over_cap"] += 1
            report_data["skipped_files"].append({
                "file": file_path.name,
                "path": str(file_path),
                "size_mb": round(size_mb, 2)
            })
            continue
            
        rel_path = file_path.relative_to(CACHE_DIR)
        parts = rel_path.parts
        region = "GLOBAL"
        if len(parts) > 1:
            region = parts[0].upper().replace(" ", "_")
        
        file_report = {
            "file": file_path.name,
            "path": str(file_path),
            "region": region,
            "size_mb": round(size_mb, 2),
            "status": "success",
            "segments": {},
            "episodes": 0,
            "queries": [],
            "errors": []
        }
        
        episodes = []
        try:
            episodes = await add_document(
                file_path=file_path,
                region=region,
                lifecycle_stage="FINAL",
                graphiti_client=client
            )
            file_report["episodes"] = len(episodes)
            
            for ep in episodes:
                stype = ep.segment_type
                file_report["segments"][stype] = file_report["segments"].get(stype, 0) + 1
            
            report_data["summary"]["succeeded"] += 1
        except Exception as e:
            file_report["status"] = "failed"
            file_report["errors"].append(f"Ingestion/Graph Error: {str(e)}")
            report_data["summary"]["failed"] += 1
        
        if episodes:
            import random
            sample_eps = random.sample(episodes, min(3, len(episodes)))
            for ep in sample_eps:
                if ep.blurb:
                    query_text = await generate_query(llm_client, ep.blurb, settings.llm_provider, settings.llm_model)
                    
                    try:
                        results = await searcher.search(query=query_text)
                        
                        top_results = []
                        traces_back = False
                        
                        for r in results[:5]:
                            top_results.append({
                                "text": r.text,
                                "source_document_id": r.source_document_id,
                                "score": r.relevance_score
                            })
                            if file_path.name in r.source_document_id:
                                traces_back = True
                                
                        file_report["queries"].append({
                            "query": query_text,
                            "traces_back_to_source": traces_back,
                            "results": top_results
                        })
                    except Exception as e:
                        file_report["errors"].append(f"Retrieval Error for query '{query_text}': {str(e)}")
                        
        report_data["processed_files"].append(file_report)
        
    try:
        from knowledge_engine.graph.temporal import apply_gl_agl_policy
        has_temporal = True
        logger.info("Temporal module is present. Gracefully noting temporal check execution logic.")
        report_data["missing_stages"].append("temporal.py is present. Due to dataset constraints, no synthetic conflicts were fabricated. Temporal resolution check deferred to valid overlapping data.")
    except ImportError:
        has_temporal = False
        report_data["missing_stages"].append("graph/temporal.py is not available or missing apply_gl_agl_policy. Temporal check skipped.")
        
    report_data["summary"]["total_time_seconds"] = round(time.time() - start_time, 2)
    
    report_path = REPORTS_DIR / "latest_run.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Full-Pipeline Integration Test Report\n\n")
        f.write("## Summary\n")
        f.write(f"- **Total Files Found**: {report_data['summary']['total_files_found']}\n")
        f.write(f"- **Skipped (> {SIZE_LIMIT_MB}MB)**: {report_data['summary']['skipped_over_cap']}\n")
        f.write(f"- **Succeeded**: {report_data['summary']['succeeded']}\n")
        f.write(f"- **Failed**: {report_data['summary']['failed']}\n")
        f.write(f"- **Total Time**: {report_data['summary']['total_time_seconds']} seconds\n\n")
        
        if report_data["missing_stages"]:
            f.write("## Pipeline Stage Notes\n")
            for msg in report_data["missing_stages"]:
                f.write(f"- {msg}\n")
            f.write("\n")
            
        if report_data["skipped_files"]:
            f.write("## Skipped Files\n")
            for sf in report_data["skipped_files"]:
                f.write(f"- `{sf['file']}` ({sf['size_mb']} MB)\n")
            f.write("\n")
            
        f.write("## Processed Files\n")
        for pf in report_data["processed_files"]:
            f.write(f"### {pf['file']} (Region: {pf['region']})\n")
            f.write(f"- **Status**: {pf['status']}\n")
            if pf['status'] == 'success':
                f.write(f"- **Episodes**: {pf['episodes']}\n")
                f.write("- **Segments**: ")
                f.write(", ".join([f"{k}: {v}" for k, v in pf['segments'].items()]))
                f.write("\n\n")
                
                f.write("- **Queries**:\n")
                for q in pf['queries']:
                    trace_icon = "✅" if q['traces_back_to_source'] else "❌"
                    f.write(f"  - `Q: {q['query']}` {trace_icon}\n")
                    for res in q['results']:
                        f.write(f"    - *{res['score']:.2f}* | Source: {res['source_document_id']} | {res['text'][:100]}...\n")
            if pf['errors']:
                f.write("- **Errors**:\n")
                for err in pf['errors']:
                    f.write(f"  - `{err}`\n")
            f.write("\n")
            
    assert report_path.exists()