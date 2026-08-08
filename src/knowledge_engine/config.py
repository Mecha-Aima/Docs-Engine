"""
config.py  —  DOC-16, DOC-32
==============================
The single shared configuration file: initialises the Graphiti client,
the LLM client, and any other cross-cutting settings needed by more than
one track.

This is the ONLY file that ingestion/, graph/, retrieval/, and mcp/
all touch early. Keep it thin — any logic that belongs to one track
should live in that track's own module, not here.

Why everything else imports from here
--------------------------------------
Two teams need the same resources early:
  - The Ingestion team (DOC-11, DOC-9) needs the LLM client for blurbs
  - The Graph team (DOC-16) needs the graph DB connection
  - The MCP team (DOC-30) needs both
Centralising them here prevents each track from building its own
initialisation and creating merge conflicts.

Owners: DOC-16 (DB connection) and DOC-32 (LLM client config).
        Coordinate changes here — this is the highest-conflict-risk file.

Settings (all from environment variables via .env / infra/.env.example)
------------------------------------------------------------------------
Graph database:
  GRAPH_BACKEND        — "falkordb" | "neo4j"  (default: "falkordb")
  FALKORDB_HOST        — e.g., "localhost"
  FALKORDB_PORT        — e.g., 6379
  NEO4J_URI            — e.g., "bolt://localhost:7687" (if using Neo4j)
  NEO4J_USER           — (if using Neo4j)
  NEO4J_PASSWORD       — (if using Neo4j)

LLM provider:
  LLM_PROVIDER         — "openrouter" | "nvidia_nim" | "groq" | "anthropic" | "openai" | "deepseek" | "gemini"
  LLM_MODEL            — model identifier, e.g. "deepseek/deepseek-r1", "meta-llama/llama-3.3-70b-instruct",
                         "claude-haiku-4-5", etc.
  LLM_API_KEY          — the provider's API key
  LLM_BATCH_MODE       — "true" | "false"  (default: "true" — use batch API)

Embedding:
  EMBEDDING_PROVIDER   — match LLM_PROVIDER by default; no need for a
                         separate embedding service (implementation plan §8.3)

Known regions:
  KNOWN_REGIONS        — comma-separated list of valid region codes, e.g.
                         "AU,MY,UK,IN" — used to validate MetadataTag.region

Governance log path:
  GOVERNANCE_LOG_PATH  — path to the JSONL review log (default:
                         "eval/governance_log.jsonl")

Implementation notes
--------------------
- Use pydantic-settings (BaseSettings) to load and validate env vars
  with type coercion and a .env file fallback. This gives free validation
  and a clear error message if a required var is missing.
- Expose get_graphiti_client() and get_llm_client() as module-level
  cached functions (functools.lru_cache or similar) so every caller gets
  the same instance without re-connecting on each import.
- The LLM client choice (Anthropic vs OpenAI etc.) should be resolved once
  at startup based on LLM_PROVIDER — do not have scattered if/else blocks
  in every module that needs to call an LLM.

FalkorDB vs Neo4j Docker note (from dependency research)
---------------------------------------------------------
The official Graphiti Docker image (`zepai/graphiti-mcp`) defaults to
Neo4j and has known issues with FalkorDB env vars (open GitHub issues
as of mid-2026). For local dev:
  - FalkorDB: run `falkordb/falkordb:latest` as a standalone container;
    point Graphiti at it via FALKORDB_HOST/PORT. This is the recommended
    path per the implementation plan (§8.1).
  - Neo4j: fallback; works with the official Graphiti Docker image directly.
See infra/docker-compose.yml for container setup.

Key references
--------------
- pydantic-settings: https://docs.pydantic.dev/latest/concepts/pydantic_settings/
- Graphiti LLM provider config:
  https://help.getzep.com/graphiti (search "LLM configuration")
- Implementation plan §8.1 (graph DB), §8.2 (LLM cost), §8.3 (embeddings)
- DOC-16, DOC-32 acceptance criteria
"""

from functools import lru_cache
from typing import Any

# ---------------------------------------------------------------------------
# TODO (DOC-32): Implement Settings using pydantic-settings BaseSettings
# ---------------------------------------------------------------------------
# from pydantic_settings import BaseSettings, SettingsConfigDict
#
# class Settings(BaseSettings):
#     model_config = SettingsConfigDict(
#         env_file=".env",
#         env_file_encoding="utf-8",
#         extra="ignore",
#     )
#
#     # LLM Provider Configuration
#     llm_provider: str = "openrouter"   # openrouter | nvidia_nim | groq | anthropic | openai | deepseek | gemini
#     llm_api_key: str = ""
#     llm_model: str = "gpt-4o-mini"     # default model for general tasks
#
#     # Embeddings Configuration
#     embedding_provider: str = "openai" # openai | voyage
#     embedding_api_key: str = ""
#     embedding_model: str = "text-embedding-3-small"
#
#     # Graph DB Configuration (FalkorDB / Neo4j)
#     graph_backend: str = "falkordb"    # falkordb | neo4j
#     falkordb_host: str = "localhost"
#     falkordb_port: int = 6379
#     neo4j_uri: str = "bolt://localhost:7687"
#     neo4j_user: str = "neo4j"
#     neo4j_password: str = "changeme"
#
#     # Known regions
#     known_regions: list[str] = ["AU", "MY", "UK", "IN"]
#
#     # Governance
#     governance_log_path: str = "eval/governance_log.jsonl"
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_settings() -> Any:
    """Return the singleton Settings instance."""
    # TODO (DOC-32): return Settings()
    raise NotImplementedError


@lru_cache(maxsize=1)
def get_graphiti_client() -> Any:
    """
    Return the singleton Graphiti client connected to the configured backend.

    Called by: ingestion/pipeline.py, mcp/server.py, retrieval/search.py
    """
    # TODO (DOC-16): implement
    # from graphiti_core import Graphiti
    # from graphiti_core.llm_client.anthropic_client import AnthropicClient  # example
    # settings = get_settings()
    # llm = AnthropicClient(config=LLMConfig(model=settings.llm_model),
    #                        api_key=settings.llm_api_key)
    # return Graphiti(uri=..., user=..., password=..., llm_client=llm)
    raise NotImplementedError


@lru_cache(maxsize=1)
def get_llm_client() -> Any:
    """
    Return the singleton LLM client for blurb generation and other direct
    LLM calls (i.e., calls NOT routed through Graphiti internally).

    Called by: ingestion/blurbs/__init__.py
    """
    # TODO (DOC-32): implement — return anthropic.Anthropic() or openai.OpenAI()
    # based on settings.llm_provider
    raise NotImplementedError
