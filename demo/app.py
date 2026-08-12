import asyncio
import json
import logging
import sys
import time
import uuid
import os
import threading
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, render_template, request

# Start a dedicated background event loop for the cached Graphiti client
_shared_loop = asyncio.new_event_loop()
_loop_thread = threading.Thread(target=_shared_loop.run_forever, daemon=True)
_loop_thread.start()

def run_async(coro):
    """Run an async coroutine on the shared background event loop."""
    return asyncio.run_coroutine_threadsafe(coro, _shared_loop).result()


# Add parent directory's src/ and root to path so imports work from the live codebase
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Load .env into os.environ
from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

UPLOAD_DIR = ROOT / "demo" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Config is loaded cleanly from knowledge_engine.config

from demo.visualize import db_graph_to_vis_network_data
from knowledge_engine.config import get_graphiti_client, get_llm_client
from knowledge_engine.ingestion.pipeline import add_document
from knowledge_engine.retrieval.search import KnowledgeSearcher

app = Flask(__name__)
logging.getLogger('werkzeug').setLevel(logging.ERROR)

def ensure_database_ready() -> None:
    """Ensure FalkorDB Docker container is running and reachable."""
    try:
        client = get_graphiti_client()
        run_async(client.driver.execute_query("MATCH (n) RETURN count(n) LIMIT 1"))
    except Exception as e:
        import subprocess
        print(f"[Demo] Database ping failed ({e}). Starting FalkorDB container...", flush=True)
        try:
            subprocess.run(
                ["docker", "compose", "-f", "infra/docker-compose.yml", "up", "-d", "falkordb"],
                cwd=str(ROOT),
                check=True,
                capture_output=True,
            )
            time.sleep(2)
        except Exception as dc_err:
            print(f"[Demo] Docker container startup error: {dc_err}", flush=True)


# In-memory run store for SSE events
_runs: dict[str, list[dict[str, Any]]] = {}
_run_results: dict[str, Any] = {}

def add_event(run_id: str, stage: str, status: str, message: str, **kwargs: Any) -> None:
    event = {"stage": stage, "status": status, "message": message, **kwargs}
    if run_id not in _runs:
        _runs[run_id] = []
    _runs[run_id].append(event)


@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/sample_docs")
def api_sample_docs():
    """Returns real document paths in the codebase for easy sample selection."""
    sample_paths = [
        ROOT / "tests" / "test_docs" / "_index.md",
        ROOT / "docs" / "sample-docs" / "internal_style_docs" / "Gitlab" / "escalation.md",
        ROOT / "docs" / "sample-docs" / "release_notes" / "tesla" / "north america" / "2026.20.6.11 (FSD 14 Lite & 14.3.6) Official Tesla Release Notes - Software Updates.pdf",
        ROOT / "docs" / "sample-docs" / "release_notes" / "tesla" / "europe" / "2026.20.1 Official Tesla Release Notes - Software Updates.pdf",
    ]
    results = []
    for p in sample_paths:
        if p.exists():
            rel_path = str(p.relative_to(ROOT))
            results.append({
                "name": p.name,
                "path": rel_path,
                "type": p.suffix.lower().lstrip("."),
            })
    return jsonify(results)

@app.route("/api/upload", methods=["POST"])
def api_upload():
    """Accepts batch document uploads (.md, .pdf, .docx, .txt) and runs them through the ingestion pipeline."""
    files = request.files.getlist("file") or request.files.getlist("files")
    if not files or all(f.filename == "" for f in files):
        return jsonify({"error": "No files uploaded"}), 400

    saved_paths = []
    for f in files:
        if f.filename:
            save_path = UPLOAD_DIR / f.filename
            f.save(save_path)
            rel_path = str(save_path.relative_to(ROOT))
            saved_paths.append(rel_path)

    run_id = str(uuid.uuid4())
    _runs[run_id] = []

    import threading
    threading.Thread(target=run_batch_simulation_task, args=(run_id, saved_paths)).start()

    return jsonify({"run_id": run_id, "file_count": len(saved_paths), "filenames": [Path(p).name for p in saved_paths]})

@app.route("/api/run", methods=["POST"])
def api_run():
    data = request.json or {}
    paths = data.get("paths")
    path_str = data.get("path")
    
    if not paths and path_str:
        if path_str.startswith("[Uploaded]") or path_str.startswith("[Batch Upload"):
            # Extract filenames after ]
            clean_str = path_str.split("]", 1)[-1].strip()
            filenames = [f.strip() for f in clean_str.split(",")]
            found_paths = []
            for fname in filenames:
                up_file = UPLOAD_DIR / fname
                if up_file.exists():
                    found_paths.append(str(up_file.relative_to(ROOT)))
                elif (ROOT / fname).exists():
                    found_paths.append(fname)
            if found_paths:
                paths = found_paths

        if not paths:
            paths = [path_str]

    if not paths:
        return jsonify({"error": "path or paths is required"}), 400
        
    run_id = str(uuid.uuid4())
    _runs[run_id] = []
    
    import threading
    threading.Thread(target=run_batch_simulation_task, args=(run_id, paths)).start()
    
    return jsonify({"run_id": run_id})


def run_batch_simulation_task(run_id: str, paths: list[str]) -> None:
    run_async(simulate_batch_pipeline(run_id, paths))

async def simulate_batch_pipeline(run_id: str, paths: list[str]) -> None:
    total = len(paths)
    try:
        graphiti_client = get_graphiti_client()
        await graphiti_client.build_indices_and_constraints()
        
        for idx, path_str in enumerate(paths, 1):
            path = Path(ROOT / path_str).resolve()
            if not path.exists():
                add_event(run_id, "parse", "error", f"File not found: {path.name}")
                continue

            def make_cb(i: int):
                def cb(stage: str, status: str, message: str) -> None:
                    prefix = f"[{i}/{total}] " if total > 1 else ""
                    add_event(run_id, stage, status, f"{prefix}{message}")
                return cb

            cb = make_cb(idx)
            cb("parse", "running", "Parsing document & extracting facts...")

            episodes = await add_document(
                file_path=path,
                graphiti_client=graphiti_client,
                use_llm_blurbs=True,
                force=True,
            )
            
            cb("parse", "complete", "Parsed")
            cb("segment", "complete", "Segmented")
            cb("blurbs", "complete", "Generated")
            cb("submit", "complete", "Saved to FalkorDB")
            
            _run_results[run_id] = {"type": "episodes", "data": episodes}

        add_event(run_id, "done", "complete", f"Batch ingestion complete ({total} document(s) processed)")
        
    except Exception as e:
        add_event(run_id, "submit", "error", f"Ingestion failed: {str(e)}")




@app.route("/api/stream/<run_id>")
def api_stream(run_id: str):
    def generate():
        last_idx = 0
        while True:
            if run_id in _runs:
                events = _runs[run_id]
                for idx in range(last_idx, len(events)):
                    event = events[idx]
                    yield f"data: {json.dumps(event)}\n\n"
                    if event.get("stage") == "done" or event.get("status") == "error":
                        return
                last_idx = len(events)
            time.sleep(0.5)
    return Response(generate(), mimetype="text/event-stream")

# Default region to visualize when the caller doesn't specify one. FalkorDB
# stores each Graphiti group_id/region as its own separate graph, not a
# property filter (see README.md "Regions are separate graphs on
# FalkorDB") -- querying client.driver directly hits whatever database it
# happens to be bound to (FALKORDB_DATABASE, "default_db" by default),
# which is a distinct, normally-empty graph from any real ingested region.
DEFAULT_VISUALIZE_REGION = "MY"


async def _fetch_db_graph(region: str | None = None):
    from knowledge_engine.mcp.handlers import _driver_for_region

    client = get_graphiti_client()
    driver = await _driver_for_region(client, region or DEFAULT_VISUALIZE_REGION)
    # The nodes and edges queries below are independent -- Cypher's LIMIT with
    # no ORDER BY returns an arbitrary subset, so if either cap is hit before
    # the other, a node can end up in the node set while its own real edges
    # got cut from the edges set. The visualization then shows it as
    # disconnected even though it isn't. Caps here (2000/4000) are sized to
    # comfortably clear the actual current graph (284 nodes, 611 edges as of
    # this comment), not a hardcoded fit to today's dataset -- if the graph
    # grows past these, the same truncation artifact returns and these caps
    # need raising again (or the query needs to derive nodes from edges
    # instead of sampling both independently).
    # Entity nodes + RELATES_TO edges only -- Episodic nodes (one per ingested
    # segment) and their MENTIONS edges to entities are provenance plumbing,
    # not part of the knowledge graph a viewer wants to see.
    nodes_res = await driver.execute_query("MATCH (n:Entity) RETURN n LIMIT 2000")
    edges_res = await driver.execute_query(
        "MATCH (a:Entity)-[r:RELATES_TO]->(b:Entity) RETURN a, r, b LIMIT 4000"
    )
    nodes_records = nodes_res[0] if nodes_res else []
    edges_records = edges_res[0] if edges_res else []
    return db_graph_to_vis_network_data(nodes_records, edges_records)

@app.route("/api/graph")
def api_graph():
    """Returns live nodes & edges directly from FalkorDB / Graphiti database or current run results."""
    run_id = request.args.get("run_id")
    region = request.args.get("region")
    if run_id and run_id in _run_results:
        result = _run_results[run_id]
        if result.get("type") == "episodes":
            episodes = result.get("data", [])
            nodes = []
            edges = []
            doc_id = "Document"
            
            if episodes:
                doc_id = getattr(episodes[0].metadata, "source_doc", None) or "Document"
                nodes.append({
                    "id": doc_id,
                    "label": f"Doc: {doc_id}",
                    "group": "document",
                    "color": {"background": "#333", "border": "#888888"},
                    "font": {"color": "#fff"},
                    "shape": "box",
                    "properties": {
                        "type": "Document",
                        "source": doc_id
                    }
                })
                
                for ep in episodes:
                    ep_id = ep.episode_id
                    page = None
                    section_path = "Segment"
                    if ep.metadata and ep.metadata.extra:
                        if "page_range" in ep.metadata.extra and ep.metadata.extra["page_range"]:
                            page = ep.metadata.extra["page_range"][0]
                        if "section_path" in ep.metadata.extra and ep.metadata.extra["section_path"]:
                            section_path = ep.metadata.extra["section_path"]
                            
                    nodes.append({
                        "id": ep_id,
                        "label": section_path,
                        "group": "entity",
                        "color": {"background": "#58a6ff", "border": "#fff"},
                        "font": {"color": "#fff"},
                        "shape": "dot",
                        "size": 15,
                        "properties": {
                            "type": "Segment",
                            "source": doc_id,
                            "blurb": ep.blurb,
                            "page": page
                        }
                    })
                    
                    edges.append({
                        "from": doc_id,
                        "to": ep_id,
                        "label": "HasSegment",
                        "color": {"color": "#666", "highlight": "#58a6ff"},
                        "arrows": {"to": {"enabled": True, "scaleFactor": 1.2}},
                        "font": {"size": 11, "strokeWidth": 3, "strokeColor": "#161b22", "color": "#ccc"}
                    })
                    
            if nodes:
                return jsonify({"nodes": nodes, "edges": edges})

    try:
        graph_data = run_async(_fetch_db_graph(region))
        return jsonify(graph_data)
    except Exception as e:
        logging.error(f"[Demo] Graph query warning: {e}", exc_info=True)
        return jsonify({"nodes": [], "edges": []})

@app.route("/api/query", methods=["POST"])
def api_query():
    """Queries the live FalkorDB graph using KnowledgeSearcher and synthesizes a grounded answer."""
    data = request.json or {}
    query_str = data.get("query", "").strip()
    region = data.get("region") or None
    max_results = data.get("max_results", 10)
    
    if not query_str:
        return jsonify({"error": "query parameter is required"}), 400

    try:
        results = run_async(_run_knowledge_search(query_str, region, max_results))
        answer = run_async(_synthesize_answer(query_str, results))

        return jsonify({
            "query": query_str,
            "answer": answer,
            "results": [
                {
                    "text": r.text,
                    "source_document_id": r.source_document_id,
                    "region": r.region,
                    "lifecycle_stage": r.lifecycle_stage,
                    "page_range": r.page_range,
                    "relevance_score": round(r.relevance_score, 4),
                    "is_cross_region": r.is_cross_region,
                }
                for r in results
            ],
            "is_cross_region": any(r.is_cross_region for r in results),
        })
    except Exception as e:
        logging.error(f"Query endpoint error: {e}", exc_info=True)
        return jsonify({"error": f"Search failed: {str(e)}"}), 500

async def _run_knowledge_search(query: str, region: str | None, max_results: int):
    client = get_graphiti_client()
    searcher = KnowledgeSearcher(graphiti_client=client)
    return await searcher.search(query=query, region=region, max_results=max_results)

async def _synthesize_answer(query: str, results: list) -> str:
    if not results:
        return "No relevant facts or entities were found in the knowledge graph for this query."
    
    facts_summary = "\n".join(
        f"- [Score: {r.relevance_score:.3f} | Source: {r.source_document_id} | Region: {r.region}] {r.text}"
        for r in results[:8]
    )
    
    prompt = (
        f"You are the Knowledge Engine AI assistant. Answer the user's question accurately and concisely based ONLY on the following retrieved facts from the Knowledge Graph.\n\n"
        f"Retrieved Graph Facts:\n{facts_summary}\n\n"
        f"User Question: {query}\n\n"
        f"Instructions:\n"
        f"- Rely strictly on the retrieved graph facts.\n"
        f"- Cite the source document(s) in parentheses where relevant.\n"
        f"- If the facts are insufficient, state clearly what is documented."
    )
    
    try:
        llm = get_llm_client()
        resp = await llm.chat.completions.create(
            model=os.environ.get("LLM_MODEL", "gpt-4o-mini"),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=500,
        )
        return resp.choices[0].message.content or "Answer generation returned empty response."
    except Exception as e:
        logging.warning(f"LLM answer synthesis failed ({e}). Returning raw facts summary.")
        return f"Retrieved {len(results)} relevant facts from the knowledge graph:\n\n" + "\n".join(
            f"• {r.text} (Document: {r.source_document_id}, Region: {r.region})" for r in results[:5]
        )

if __name__ == "__main__":
    ensure_database_ready()
    app.run(port=5000, use_reloader=True)


