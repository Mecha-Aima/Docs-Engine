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

import os
from functools import lru_cache
from typing import Any, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# ---------------------------------------------------------------------------
class Settings(BaseSettings):
    """Runtime configuration shared by graph, ingestion, retrieval, and MCP."""

    model_config = SettingsConfigDict(
        env_file=(".env", "infra/.env.example"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = "openrouter"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_batch_mode: bool = True
    blurb_concurrency_limit: int = 5

    embedding_provider: str = "openrouter"
    embedding_api_key: str = ""
    embedding_model: str = "nvidia/nemotron-3-embed-1b:free"

    semaphore_limit: int = Field(default=5, validation_alias="SEMAPHORE_LIMIT")
    skip_extraction_min_chars: int = Field(default=50, validation_alias="SKIP_EXTRACTION_MIN_CHARS")
    skip_extraction_min_words: int = Field(default=5, validation_alias="SKIP_EXTRACTION_MIN_WORDS")
    fallback_api_key: str = Field(default="", validation_alias="FALLBACK_API_KEY")
    fallback_llm_model: str = "nvidia/nemotron-mini-4b-instruct"

    graph_backend: Literal["falkordb", "neo4j"] = "falkordb"
    falkordb_host: str = "localhost"
    falkordb_port: int = 6379
    falkordb_database: str = "default_db"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "changeme"
    neo4j_database: str = "neo4j"

    known_regions: str | list[str] = Field(
        default_factory=lambda: [
            "AU",
            "MY",
            "UK",
            "IN",
            "US",
            "EU",
            "NA",
            "OC",
            "GLOBAL",
            "NORTH_AMERICA",
            "EUROPE",
            "OCEANIA",
        ]
    )

    governance_log_path: str = "eval/governance_log.jsonl"
    merge_review_queue_path: str = "eval/merge_review_queue.jsonl"

    @field_validator("known_regions", mode="before")
    @classmethod
    def _parse_known_regions(cls, value: Any) -> list[str]:
        if isinstance(value, str):
            return [part.strip().upper() for part in value.split(",") if part.strip()]
        if isinstance(value, list | tuple):
            return [str(part).strip().upper() for part in value if str(part).strip()]
        return ["AU", "MY", "UK", "IN", "US", "EU", "NA", "OC", "GLOBAL"]
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_settings() -> Any:
    """Return the singleton Settings instance."""
    settings = Settings()
    os.environ["SEMAPHORE_LIMIT"] = str(settings.semaphore_limit)
    return settings


from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig


class CustomOpenAIEmbedder(OpenAIEmbedder):
    """Embedder wrapper ensuring float encoding format for open-weights / free API compatibility."""

    async def create(self, input_data: Any) -> list[float]:
        result = await self.client.embeddings.create(
            input=input_data,
            model=self.config.embedding_model,
            encoding_format="float",
        )
        return result.data[0].embedding[: self.config.embedding_dim]

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        result = await self.client.embeddings.create(
            input=input_data_list,
            model=self.config.embedding_model,
            encoding_format="float",
        )
        return [embedding.embedding[: self.config.embedding_dim] for embedding in result.data]


def get_graphiti_client() -> Any:
    """
    Return the singleton Graphiti client connected to the configured backend.

    Called by: ingestion/pipeline.py, mcp/server.py, retrieval/search.py
    """
    from graphiti_core import Graphiti
    from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
    from graphiti_core.llm_client.config import LLMConfig
    from graphiti_core.llm_client.openai_client import OpenAIClient

    settings = get_settings()

    fallback_key = os.environ.get("FALLBACK_API_KEY") or getattr(settings, "fallback_api_key", "")
    use_nvidia = (
        settings.llm_provider == "nvidia_nim"
        or settings.llm_api_key.startswith("nvapi-")
    )
    if not use_nvidia and not settings.llm_api_key and fallback_key.startswith("nvapi-"):
        use_nvidia = True

    if use_nvidia:
        llm_key = settings.llm_api_key if settings.llm_api_key.startswith("nvapi-") else fallback_key
        base_url = os.environ.get("LLM_BASE_URL") or "https://integrate.api.nvidia.com/v1"
        llm_model = os.environ.get("LLM_MODEL") or "meta/llama-3.1-8b-instruct"
        embedding_model = "nvidia/nemotron-3-embed-1b"
    else:
        llm_key = settings.llm_api_key
        base_url = os.environ.get("LLM_BASE_URL") or "https://openrouter.ai/api/v1"
        llm_model = settings.llm_model
        embedding_model = settings.embedding_model

    llm_config = LLMConfig(api_key=llm_key, model=llm_model, base_url=base_url)
    embedder_config = OpenAIEmbedderConfig(
        api_key=settings.embedding_api_key or llm_key,
        embedding_model=embedding_model,
    )

    llm_client = OpenAIClient(llm_config)
    embedder = CustomOpenAIEmbedder(embedder_config)
    embedder.client.base_url = base_url
    cross_encoder = OpenAIRerankerClient(llm_config)

    if settings.graph_backend == "falkordb":
        from graphiti_core.driver.falkordb_driver import FalkorDriver

        driver = FalkorDriver(
            host=settings.falkordb_host,
            port=settings.falkordb_port,
            database=settings.falkordb_database,
        )
        return Graphiti(graph_driver=driver, llm_client=llm_client, embedder=embedder, cross_encoder=cross_encoder)

    return Graphiti(
        uri=settings.neo4j_uri,
        user=settings.neo4j_user,
        password=settings.neo4j_password,
        llm_client=llm_client,
        embedder=embedder,
        cross_encoder=cross_encoder,
    )


@lru_cache(maxsize=1)
def get_llm_client() -> Any:
    """
    Return the singleton LLM client for blurb generation and other direct
    LLM calls (i.e., calls NOT routed through Graphiti internally).

    Called by: ingestion/blurbs/__init__.py
    """
    settings = get_settings()
    if settings.llm_provider == "anthropic":
        from anthropic import AsyncAnthropic

        return AsyncAnthropic(api_key=settings.llm_api_key or None)

    from openai import AsyncOpenAI

    fallback_key = os.environ.get("FALLBACK_API_KEY") or getattr(settings, "fallback_api_key", "")
    use_nvidia = (
        settings.llm_provider == "nvidia_nim"
        or settings.llm_api_key.startswith("nvapi-")
    )
    if not use_nvidia and not settings.llm_api_key and fallback_key.startswith("nvapi-"):
        use_nvidia = True

    llm_key = settings.llm_api_key if (not use_nvidia or settings.llm_api_key.startswith("nvapi-")) else fallback_key
    base_url = os.environ.get("LLM_BASE_URL") or (
        "https://integrate.api.nvidia.com/v1" if use_nvidia else "https://openrouter.ai/api/v1"
    )

    return AsyncOpenAI(
        api_key=llm_key or "missing-api-key",
        base_url=base_url,
    )


@lru_cache(maxsize=1)
def get_fallback_llm_client() -> Any:
    """Return the fallback LLM client targeting OpenRouter."""
    settings = get_settings()
    fallback_key = (
        os.environ.get("OPENROUTER_API_KEY")
        or os.environ.get("FALLBACK_API_KEY")
        or getattr(settings, "fallback_api_key", "")
    )
    
    from openai import AsyncOpenAI
    return AsyncOpenAI(
        api_key=fallback_key or "missing-api-key",
        base_url="https://openrouter.ai/api/v1",
    )

