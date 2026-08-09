# Graphiti MCP Server — Full Reference

The MCP server lives at `mcp_server/` in the Graphiti repo, built on the **FastMCP** framework (`from mcp.server.fastmcp import FastMCP`). It's an experimental, actively-developed component — check `mcp_server/src/graphiti_mcp_server.py` in the repo against this reference before relying on exact internals, since tool signatures can shift between releases.

## Quick start (FalkorDB, the default)

```bash
git clone https://github.com/getzep/graphiti.git
cd graphiti/mcp_server
docker compose up
```
Starts one container with: HTTP transport at `http://localhost:8000/mcp/`, FalkorDB on `localhost:6379` (web UI at `localhost:3000`), and an OpenAI-backed LLM. Health check at `http://localhost:8000/health`.

**Neo4j instead:**
```bash
docker compose -f docker/docker-compose-neo4j.yml up
```
Default Neo4j credentials in this setup: `neo4j` / `demodemo`, bolt at `bolt://neo4j:7687`, browser UI at `localhost:7474`.

**Standalone (existing DB, no Docker for the server itself):**
```bash
cd mcp_server && uv sync
uv run main.py --database-provider neo4j    # or falkordb
```

All Docker Compose commands must run from the `mcp_server/` directory so the `.env` file loads correctly.

## Configuration

Precedence: **CLI args > environment variables > `config.yaml`**.

```yaml
server:
  transport: "http"   # or "stdio"

llm:
  provider: "openai"  # openai | anthropic | gemini | groq | azure_openai
  model: "gpt-5.5"

database:
  provider: "falkordb"  # falkordb | neo4j
  providers:
    falkordb:
      uri: "redis://localhost:6379"
      password: ""
      database: "default_db"
    neo4j:
      uri: "bolt://localhost:7687"
      username: "neo4j"
      password: "your_password"
      database: "neo4j"

graphiti:
  entity_types:
    - name: "Preference"
      description: "User preferences, choices, opinions, or selections"
    - name: "Requirement"
      description: "Specific needs, features, or functionality that must be fulfilled"
    # ... plus edge_types and edge_type_map keys, same shape as direct graphiti-core usage
```

`config.yaml` supports env-var expansion: `${VAR_NAME}` or `${VAR_NAME:default}`.

**Built-in entity types shipped by default:** `Preference`, `Requirement`, `Procedure`, `Location`, `Event`, `Person`, `Organization`, `Document`, `Topic` (fallback), `Object` (fallback). These are registered as rich typed models (not just labels) — extraction populates their attributes. If you're defining your own domain-specific `entity_types` (per `graphiti-knowledge-graph`), you'll typically replace this default list rather than layering on top of it — check the current `config.yaml` shipped with your Graphiti version, since defaults have changed between releases (older versions shipped attribute-free types under the same names).

**Ollama / local models**, configured as an OpenAI-compatible endpoint:
```yaml
llm:
  provider: "openai"
  model: "gpt-oss:120b"
  api_base: "http://localhost:11434/v1"
  api_key: "ollama"
embedder:
  provider: "sentence_transformers"
  model: "all-MiniLM-L6-v2"
```

## Available tools

- `add_memory` — add an episode (text/JSON/message). Supports bi-temporal `reference_time`, `excluded_entity_types`, `custom_extraction_instructions`, `previous_episode_uuids`, `update_communities`, and saga-related params.
- `add_triplet` — add a single fact directly, bypassing extraction.
- `search_nodes` — search entities; supports `entity_types` and `center_node_uuid`.
- `search_memory_facts` — search facts/edges; supports `edge_types`, `center_node_uuid`, and `valid_at`/`invalid_at` date-range filters.
- `summarize_saga` — generate/refresh a running summary across a saga's episodes.
- `build_communities` — run community detection.
- `get_episode_entities` — trace provenance: entities/facts produced by given episode UUID(s).
- `delete_entity_edge`, `delete_episode`, `get_entity_edge`, `get_episodes`, `clear_graph`, `get_status`.

Episode ingestion is processed through an **asynchronous queue**, sequenced per group (so episodes added to the same `group_id` process in order, avoiding race conditions on entity resolution within that group) — don't assume `add_memory` calls complete synchronously in the order you issued them across different groups.

## Client integration

**Claude Desktop** (stdio, since Claude Desktop doesn't natively speak HTTP — use `mcp-remote` as a gateway to the server's HTTP endpoint):
```json
{
  "mcpServers": {
    "graphiti-memory": {
      "command": "npx",
      "args": ["mcp-remote", "http://localhost:8000/mcp/"]
    }
  }
}
```
Or run the server itself over stdio directly (no gateway needed) if you're not using the Docker Compose HTTP setup:
```json
{
  "mcpServers": {
    "graphiti-memory": {
      "transport": "stdio",
      "command": "/path/to/uv",
      "args": ["run", "--directory", "/path/to/graphiti/mcp_server", "main.py", "--transport", "stdio"],
      "env": {
        "OPENAI_API_KEY": "sk-...", "MODEL_NAME": "gpt-5.5",
        "NEO4J_URI": "bolt://localhost:7687", "NEO4J_USER": "neo4j", "NEO4J_PASSWORD": "..."
      }
    }
  }
}
```

**Cursor / VS Code / other HTTP clients:**
```json
{ "mcpServers": { "graphiti-memory": { "url": "http://localhost:8000/mcp/" } } }
```

**Group ID at server startup:**
```bash
uv run main.py --group-id my-project
```
If unset, defaults to `"main"`. For a multi-partition setup (regions, tenants), decide up front whether you want one server instance per partition (simplest, but N server processes to run/monitor) or one server with a custom fan-out tool across partitions (more setup, one process) — see `custom-tools.md`.

## Concurrency tuning by provider (`SEMAPHORE_LIMIT`, default `10`)

| Provider / tier | Suggested `SEMAPHORE_LIMIT` |
|---|---|
| OpenAI Tier 1 (free, 3 RPM) | 1–2 |
| OpenAI Tier 2 (60 RPM) | 5–8 |
| OpenAI Tier 3 (500 RPM) | 10–15 |
| OpenAI Tier 4 (5,000 RPM) | 20–50 |
| Anthropic default tier (50 RPM) | 5–8 |
| Anthropic high tier (1,000 RPM) | 15–30 |
| Azure OpenAI | consult your quota in the Azure Portal; start conservative |
| Ollama (local) | 1–5, hardware-dependent |

Symptoms of **too high**: `429` errors, inflated cost from wasted parallel retries. Symptoms of **too low**: slow throughput, underused quota. Watch server logs for `429`s and your provider dashboard for actual request rates, not just guesswork.

## Docker deployment options

```bash
docker compose up                                          # FalkorDB combined (default, simplest)
docker compose -f docker/docker-compose-neo4j.yml up        # Neo4j, separate containers
docker compose -f docker/docker-compose-falkordb.yml up     # FalkorDB, separate containers
```
A pre-built image is published at `zepai/knowledge-graph-mcp`. Configure API keys via a `.env` file in `mcp_server/` (copy `.env.example`) — Docker Compose commands must run from that directory for the `.env` file to load.

## Telemetry

The MCP server inherits `graphiti-core`'s anonymous telemetry (anonymous ID, OS/Python version, provider/database *choice* — never API keys, graph content, or file paths). Disable with `GRAPHITI_TELEMETRY_ENABLED=false` in the environment or `.env` file.
