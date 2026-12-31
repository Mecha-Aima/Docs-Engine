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
from werkzeug.utils import secure_filename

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

# Must be set before the ingestion pipeline (and transitively docling/torch)
# is imported below. Without it, PDF ingestion (never triggered by .md files,
# which skip Docling's CV/layout pipeline entirely) fails outright on Windows:
# Docling's layout/table models attempt torch.compile(), which needs MSVC's
# cl.exe. Without Visual Studio Build Tools on PATH, that JIT compile fails
# with InvalidCxxCompiler, and the fallback path cascades into std::bad_alloc
# crashes that abort the whole conversion. scripts/test_tesla_pipeline.py
# already sets this; the demo app was missing it, which is why PDFs "worked"
# from the CLI script but failed through the web upload.
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HUGGINGFACE_HUB_VERBOSITY", "error")

UPLOAD_DIR = ROOT / "demo" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
API_BASE_URL = os.getenv("DEMO_API_BASE_URL", "").strip().rstrip("/")
ALLOWED_ORIGIN = os.getenv("DEMO_ALLOWED_ORIGIN", "*").strip() or "*"

# Config is loaded cleanly from knowledge_engine.config

from demo.visualize import db_graph_to_vis_network_data
from knowledge_engine.config import get_graphiti_client, get_llm_client, ensure_indices, get_settings
from knowledge_engine.ingestion.pipeline import add_document
from knowledge_engine.retrieval.search import KnowledgeSearcher

app = Flask(__name__)
# Request logging stays on: silencing werkzeug to ERROR hid whether a request
# ever reached the server at all, which made a browser-side connection stall
# (see api_stream) look identical to a dead backend. Set DEMO_QUIET_LOGS=1 to
# get the old quiet behaviour back.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logging.getLogger("werkzeug").setLevel(
    logging.ERROR if os.getenv("DEMO_QUIET_LOGS") == "1" else logging.INFO
)


@app.after_request
def add_cors_headers(response):
    """Allow the demo frontend to call the API from another origin when needed."""
    if request.path.startswith("/api/"):
        response.headers.setdefault("Access-Control-Allow-Origin", ALLOWED_ORIGIN)
        response.headers.setdefault("Access-Control-Allow-Headers", "Content-Type")
        response.headers.setdefault("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
    return response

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
# run_id -> worker Thread, so api_stream can tell "still working" apart from
# "died without emitting a terminal event" and close the stream either way.
_run_workers: dict[str, threading.Thread] = {}

# Upper bound on a single SSE connection. Ingestion of a large PDF is slow
# (one sequential LLM call per episode), so this is generous -- it exists to
# guarantee the connection is eventually released, not to bound ingestion.
SSE_MAX_SECONDS = int(os.getenv("DEMO_SSE_MAX_SECONDS", "7200"))

def add_event(run_id: str, stage: str, status: str, message: str, **kwargs: Any) -> None:
    event = {"stage": stage, "status": status, "message": message, **kwargs}
    if run_id not in _runs:
        _runs[run_id] = []
    _runs[run_id].append(event)


@app.route("/")
def index():
    return render_template("index.html", api_base_url=API_BASE_URL)

@app.route("/api/models")
def api_models():
    """
    Lists models available to whichever LLM provider is configured (via
    LLM_PROVIDER/.env), for the model-picker dropdown.

    Deliberately provider-generic: this dev environment is pinned to a local
    LM Studio server (no budget for a paid API here), but the person
    integrating this doesn't have to be -- config.py already supports
    OpenAI/Anthropic/Gemini/DeepSeek/OpenRouter/local passthroughs, and this
    endpoint has to work whichever one is configured. It calls the *standard*
    OpenAI-compatible `/v1/models` listing via get_llm_client() rather than
    any LM-Studio-specific endpoint, and degrades to an empty list (not an
    error) for providers/clients that don't expose one (e.g. Anthropic's
    client has no `.models.list()` here) -- the frontend always keeps a
    free-text field alongside this dropdown so a chosen model is never
    blocked on discovery working.
    """
    settings = get_settings()
    models: list[str] = []
    try:
        llm = get_llm_client()
        if hasattr(llm, "models") and hasattr(llm.models, "list"):
            listing = run_async(_list_models(llm))
            models = sorted({m.id for m in getattr(listing, "data", listing)})
    except Exception as e:
        logging.warning(f"[Demo] Model listing unavailable for provider {settings.llm_provider!r}: {e}")

    return jsonify({"models": models, "current": settings.llm_model, "provider": settings.llm_provider})

async def _list_models(llm):
    # asyncio.run_coroutine_threadsafe() (inside run_async()) requires an
    # actual coroutine object -- the openai SDK's .models.list() returns an
    # awaitable AsyncPaginator, which satisfies `await` but fails
    # asyncio.iscoroutine(), so it has to be awaited inside a real `async def`
    # first. Every other run_async() call site in this file already goes
    # through a small wrapper like this one; this endpoint just needs the
    # same treatment.
    return await llm.models.list()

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
        name = secure_filename(f.filename or "")
        if name:
            save_path = UPLOAD_DIR / name
            f.save(save_path)
            rel_path = str(save_path.relative_to(ROOT))
            saved_paths.append(rel_path)

    print(f"[Demo] Received upload of {len(saved_paths)} file(s): {[Path(p).name for p in saved_paths]}", flush=True)

    run_id = str(uuid.uuid4())
    _runs[run_id] = []

    worker = threading.Thread(
        target=run_batch_simulation_task, args=(run_id, saved_paths), daemon=True
    )
    _run_workers[run_id] = worker
    worker.start()

    return jsonify({
        "run_id": run_id, 
        "file_count": len(saved_paths), 
        "filenames": [Path(p).name for p in saved_paths],
        "paths": saved_paths
    })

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

    worker = threading.Thread(
        target=run_batch_simulation_task, args=(run_id, paths), daemon=True
    )
    _run_workers[run_id] = worker
    worker.start()

    return jsonify({"run_id": run_id})


def run_batch_simulation_task(run_id: str, paths: list[str]) -> None:
    # simulate_batch_pipeline has its own try/except, but anything raised
    # *around* it (submitting to the shared loop, the loop being dead) would
    # otherwise kill this thread with no terminal event, leaving the client's
    # EventSource hanging until it times out.
    try:
        run_async(simulate_batch_pipeline(run_id, paths))
    except Exception as e:
        logging.exception("[Demo] Ingestion worker crashed for run %s", run_id)
        add_event(run_id, "submit", "error", f"Ingestion worker crashed: {e}")

async def simulate_batch_pipeline(run_id: str, paths: list[str]) -> None:
    total = len(paths)
    print(f"[Demo] Starting batch pipeline for run {run_id} with {total} files...", flush=True)
    regions_used: set[str] = set()
    try:
        graphiti_client = get_graphiti_client()
        await ensure_indices(graphiti_client)
        print("[Demo] Database indices verified.", flush=True)

        for idx, path_str in enumerate(paths, 1):
            path = Path(ROOT / path_str).resolve()
            if not path.exists():
                print(f"[Demo] File not found: {path}", flush=True)
                add_event(run_id, "parse", "error", f"File not found: {path.name}")
                continue

            def make_cb(i: int):
                def cb(stage: str, status: str, message: str) -> None:
                    prefix = f"[{i}/{total}] " if total > 1 else ""
                    add_event(run_id, stage, status, f"{prefix}{message}")
                return cb

            cb = make_cb(idx)
            cb("parse", "running", "Parsing document layout...")
            print(f"[Demo] [{idx}/{total}] Ingesting {path.name} via add_document...", flush=True)

            # Real per-stage/per-episode progress from the pipeline itself.
            # Previously all four stages were marked complete in one burst
            # *after* add_document() returned, so the UI sat on "Pending"
            # for the entire run (tens of minutes on a large PDF) and then
            # jumped straight to done -- indistinguishable from a hang.
            episodes = await add_document(
                file_path=path,
                graphiti_client=graphiti_client,
                use_llm_blurbs=True,
                force=True,
                progress_cb=cb,
            )

            print(f"[Demo] [{idx}/{total}] Successfully extracted {len(episodes) if episodes else 0} episodes.", flush=True)

            # add_document() only returns the pre-submission Episode objects
            # (content, blurb, metadata) -- the entities/relationships the
            # LLM actually extracted live only in FalkorDB, not on this
            # return value. Track which region(s) this run wrote to so
            # /api/graph can pull the real post-extraction graph back out
            # instead of faking a Document->Segment outline from data that
            # was never inspected for entities/facts.
            if episodes:
                regions_used.add(getattr(episodes[0].metadata, "region", None) or "GLOBAL")

        _run_results[run_id] = {"type": "graph", "regions": sorted(regions_used) or ["GLOBAL"]}

        print(f"[Demo] Batch ingestion complete ({total} document(s) processed)", flush=True)
        add_event(run_id, "done", "complete", f"Batch ingestion complete ({total} document(s) processed)")
        
    except Exception as e:
        print(f"[Demo] Pipeline error: {e}", flush=True)
        import traceback
        traceback.print_exc()
        add_event(run_id, "submit", "error", f"Ingestion failed: {str(e)}")




@app.route("/api/stream/<run_id>")
def api_stream(run_id: str):
    """
    Stream pipeline events for a run.

    Every exit path below matters. This loop used to be an unconditional
    `while True` that only returned on a terminal event, so any run that died
    without emitting one (worker thread crashed, unknown run_id, server
    restarted while the page stayed open) held the connection open forever.
    Browsers cap concurrent connections to one origin at ~6, so a handful of
    those leaked streams exhausted the pool and every later fetch -- including
    /api/upload -- sat queued in the browser and was never sent. That presents
    as a permanently "Uploading..." button with *no* server-side log line,
    because the request genuinely never arrived.
    """
    def generate():
        last_idx = 0
        started = time.monotonic()
        last_heartbeat = started

        while True:
            worker = _run_workers.get(run_id)

            if run_id not in _runs:
                yield f"data: {json.dumps({'stage': 'done', 'status': 'error', 'message': 'Unknown or expired run id.'})}\n\n"
                return

            events = _runs[run_id]
            for idx in range(last_idx, len(events)):
                event = events[idx]
                yield f"data: {json.dumps(event)}\n\n"
                if event.get("stage") == "done" or event.get("status") == "error":
                    return
            last_idx = len(events)

            # Worker finished without a terminal event -> it died (an
            # exception outside simulate_batch_pipeline's own try, a killed
            # thread). Close the stream instead of hanging on it.
            if worker is not None and not worker.is_alive():
                yield f"data: {json.dumps({'stage': 'done', 'status': 'error', 'message': 'Ingestion worker exited unexpectedly. Check the server log.'})}\n\n"
                return

            now = time.monotonic()
            if now - started > SSE_MAX_SECONDS:
                yield f"data: {json.dumps({'stage': 'done', 'status': 'error', 'message': f'Stream timed out after {SSE_MAX_SECONDS}s. Ingestion may still be running -- check the server log.'})}\n\n"
                return

            # SSE comment frame: keeps the connection demonstrably alive
            # without being delivered to onmessage.
            if now - last_heartbeat > 15:
                last_heartbeat = now
                yield ": keep-alive\n\n"

            time.sleep(0.5)

    return Response(generate(), mimetype="text/event-stream")

# Default region to visualize when the caller doesn't specify one. FalkorDB
# stores each Graphiti group_id/region as its own separate graph, not a
# property filter (see README.md "Regions are separate graphs on
# FalkorDB") -- querying client.driver directly hits whatever database it
# happens to be bound to (FALKORDB_DATABASE, "default_db" by default),
# which is a distinct, normally-empty graph from any real ingested region.
DEFAULT_VISUALIZE_REGION = "MY"


async def _fetch_db_graph(region: str | list[str] | None = None):
    from knowledge_engine.mcp.handlers import _driver_for_region

    regions = region if isinstance(region, list) else [region or DEFAULT_VISUALIZE_REGION]

    client = get_graphiti_client()
    all_nodes_records = []
    all_edges_records = []
    for reg in regions:
        driver = await _driver_for_region(client, reg)
        # The nodes and edges queries below are independent -- Cypher's LIMIT with
        # no ORDER BY returns an arbitrary subset, so if either cap is hit before
        # the other, a node can end up in the node set while its own real edges
        # got cut from the edges set. The visualization then shows it as
        # disconnected even though it isn't. Caps here (2000/4000) are sized to
        # comfortably clear the actual current graph (284 nodes, 611 edges as of
        # this comment) per region, not a hardcoded fit to today's dataset -- if
        # a region's graph grows past these, the same truncation artifact
        # returns and these caps need raising again (or the query needs to
        # derive nodes from edges instead of sampling both independently).
        # Entity nodes + RELATES_TO edges only -- Episodic nodes (one per
        # ingested segment) and their MENTIONS edges to entities are
        # provenance plumbing, not part of the knowledge graph a viewer wants
        # to see.
        nodes_res = await driver.execute_query("MATCH (n:Entity) RETURN n LIMIT 2000")
        edges_res = await driver.execute_query(
            "MATCH (a:Entity)-[r:RELATES_TO]->(b:Entity) RETURN a, r, b LIMIT 4000"
        )
        all_nodes_records.extend(nodes_res[0] if nodes_res else [])
        all_edges_records.extend(edges_res[0] if edges_res else [])
    return db_graph_to_vis_network_data(all_nodes_records, all_edges_records)

@app.route("/api/graph")
def api_graph():
    """Returns live nodes & edges directly from FalkorDB / Graphiti database or current run results."""
    run_id = request.args.get("run_id")
    region = request.args.get("region")

    fetch_region = region
    if run_id and run_id in _run_results:
        result = _run_results[run_id]
        if result.get("type") == "graph":
            # Pull the real post-extraction entities/facts for whichever
            # region(s) this run actually wrote to, rather than a synthetic
            # Document->Segment outline that never reflected what the LLM
            # extracted.
            fetch_region = result.get("regions") or region

    try:
        graph_data = run_async(_fetch_db_graph(fetch_region))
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
    mode = data.get("mode") or "graphrag"
    if mode not in ("graphrag", "rag"):
        return jsonify({"error": f"mode must be 'graphrag' or 'rag', got {mode!r}"}), 400
    model = data.get("model") or None

    if not query_str:
        return jsonify({"error": "query parameter is required"}), 400

    try:
        results = run_async(_run_knowledge_search(query_str, region, max_results, mode))
        answer = run_async(_synthesize_answer(query_str, results, model))

        return jsonify({
            "query": query_str,
            "mode": mode,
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

async def _run_knowledge_search(query: str, region: str | None, max_results: int, mode: str = "graphrag"):
    client = get_graphiti_client()
    searcher = KnowledgeSearcher(graphiti_client=client)
    return await searcher.search(query=query, region=region, max_results=max_results, mode=mode)

def _looks_degenerate(text: str) -> bool:
    """
    Detect a local-model repetition-loop response (e.g. hundreds of repeated
    '?' characters) before it reaches the user. Constrained/local decoding
    can get stuck emitting the same token until max_tokens cuts it off, and
    that response is well-formed enough (non-empty, no exception) to slip
    past the existing try/except fallback.
    """
    stripped = text.strip()
    if len(stripped) < 20:
        return False
    most_common_count = max(stripped.count(c) for c in set(stripped))
    return most_common_count / len(stripped) > 0.4


async def _synthesize_answer(query: str, results: list, model: str | None = None) -> str:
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
    
    fallback = f"Retrieved {len(results)} relevant facts from the knowledge graph:\n\n" + "\n".join(
        f"• {r.text} (Document: {r.source_document_id}, Region: {r.region})" for r in results[:5]
    )

    try:
        llm = get_llm_client()
        settings = get_settings()
        resp = await llm.chat.completions.create(
            model=model or settings.llm_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=500,
        )
        content = resp.choices[0].message.content
        if not content:
            return "Answer generation returned empty response."
        if _looks_degenerate(content):
            logging.warning(
                "LLM answer synthesis returned a degenerate/repetition-loop response "
                "(%d chars). Returning raw facts summary instead.", len(content)
            )
            return fallback
        return content
    except Exception as e:
        logging.warning(f"LLM answer synthesis failed ({e}). Returning raw facts summary.")
        return fallback

if __name__ == "__main__":
    ensure_database_ready()
    app.run(port=5000, use_reloader=True)


