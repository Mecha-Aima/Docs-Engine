"""
config.py  —  DOC-16, DOC-32
==============================
The single shared configuration file: initialises the Graphiti client,
the LLM client, and any other cross-cutting settings needed by more than
one track.

This is the ONLY file that ingestion/, graph/, retrieval/, and mcp/
all touch early. Keep it thin — any logic that belongs to one track
should live in that track's own module, not here.

Owners: DOC-16 (DB connection) and DOC-32 (LLM client config).
        Coordinate changes here — this is the highest-conflict-risk file.

All settings come from environment variables / `.env`.
See `infra/.env.example` for the full documented list.

Verified against graphiti-core 0.29.3
--------------------------------------
- `Graphiti(graph_driver=...)` is the supported way to use a non-Neo4j
  backend. Passing `uri=`/`user=`/`password=` silently constructs a
  Neo4jDriver, so FalkorDB MUST go through `FalkorDriver`.
- `Graphiti` requires an embedder for search to work at all. It defaults
  to `OpenAIEmbedder()`, which reads OPENAI_API_KEY from the environment —
  so it fails confusingly when a non-OpenAI provider is configured.
  We always pass one explicitly.
- The cross-encoder is only used by the `*_CROSS_ENCODER` search recipes.
  We default to RRF recipes (see mcp/handlers.py), so a cross-encoder is
  optional; we still wire one when the provider supports it.
"""

from __future__ import annotations

import logging
import os
from contextlib import suppress
from functools import lru_cache
from typing import Annotated, Any, Literal
from urllib.parse import urlparse

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

logger = logging.getLogger(__name__)

# Providers that speak the OpenAI wire protocol but live at a different host.
# Using OpenAIGenericClient (not OpenAIClient) for these matters: the generic
# client can fall back to `json_object` structured output for providers that
# do not implement `json_schema` constrained decoding.
OPENAI_COMPATIBLE_BASE_URLS: dict[str, str] = {
    "openrouter": "https://openrouter.ai/api/v1",
    "nvidia_nim": "https://integrate.api.nvidia.com/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "lmstudio": "http://localhost:1234/v1",
}

LOCAL_OPENAI_COMPATIBLE_PROVIDERS = {"lmstudio"}


def _is_local_base_url(base_url: str | None) -> bool:
    """Return True when the OpenAI-compatible endpoint points at localhost."""
    if not base_url:
        return False

    parsed = urlparse(base_url)
    hostname = (parsed.hostname or "").lower()
    return hostname in {"localhost", "127.0.0.1", "::1"}


GraphBackend = Literal["falkordb", "neo4j"]


class Settings(BaseSettings):
    """Environment-backed settings, loaded once per process."""

    # Reading `infra/.env.example` as a fallback comes from the retrieval
    # track: with no real `.env` present the committed defaults still load, so
    # a fresh clone can import this module without a setup step.
    #
    # ORDER IS LOAD-BEARING AND COUNTERINTUITIVE. pydantic-settings gives the
    # LAST file priority, so `(".env", "infra/.env.example")` — the obvious
    # reading — makes the example file win, and every developer with a real
    # key silently authenticates with `LLM_API_KEY=your_api_key_here`. The
    # symptom is a 401 from the provider while `.env` plainly contains a valid
    # key. The example must come first so `.env` overrides it.
    model_config = SettingsConfigDict(
        env_file=("infra/.env.example", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Rate limiting and Extraction Tuning (DOC-48, DOC-51) --------------
    blurb_concurrency_limit: int = 5
    semaphore_limit: int = Field(default=5, validation_alias="SEMAPHORE_LIMIT")
    skip_extraction_min_chars: int = Field(default=50, validation_alias="SKIP_EXTRACTION_MIN_CHARS")
    skip_extraction_min_words: int = Field(default=5, validation_alias="SKIP_EXTRACTION_MIN_WORDS")

    # --- Graph database (DOC-16) -------------------------------------------
    graph_backend: GraphBackend = "falkordb"
    falkordb_host: str = "localhost"
    falkordb_port: int = 6379
    falkordb_username: str | None = None
    falkordb_password: str | None = None
    falkordb_database: str = "default_db"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "changeme"
    neo4j_database: str = "neo4j"

    # --- LLM provider (DOC-32) ---------------------------------------------
    llm_provider: str = "gemini"
    llm_model: str = "gemini-3.6-flash"
    llm_api_key: str = ""
    llm_base_url: str | None = None
    llm_temperature: float = 0.0

    # How structured extraction output is requested from OpenAI-compatible
    # passthrough providers (OpenRouter, NVIDIA NIM, DeepSeek). None = choose
    # automatically; see `build_llm_client`. Ignored by the native
    # anthropic/gemini/groq/openai clients.
    llm_structured_output_mode: Literal["json_schema", "json_object"] | None = None

    # --- Embeddings (implementation plan §8.3) ------------------------------
    # Defaults to the LLM provider so there is only one account to manage.
    # Override only when the LLM provider has no embeddings endpoint
    # (Anthropic and Groq do not).
    embedding_provider: str | None = None
    embedding_model: str = "gemini-embedding-001"
    embedding_api_key: str | None = None
    embedding_base_url: str | None = None
    embedding_dim: int = 1024

    @property
    def resolved_llm_api_key(self) -> str:
        return (
            self.llm_api_key
            or os.environ.get("GEMINI_API_KEY", "")
            or os.environ.get("OPENAI_API_KEY", "")
            or os.environ.get("OPENROUTER_API_KEY", "")
            or os.environ.get("ANTHROPIC_API_KEY", "")
        )

    # --- Regions (DOC-10) ---------------------------------------------------
    # NoDecode is required: without it pydantic-settings JSON-decodes any
    # complex-typed field before validators run, so the documented
    # `KNOWN_REGIONS=AU,MY,UK,IN` form in .env.example raises a
    # JSONDecodeError at import time instead of reaching `_split_regions`.
    #
    # The wider default list comes from the retrieval track, which needs
    # continent/global buckets as well as country codes. "IN" is deliberately
    # absent — see `_warn_on_unsafe_region_codes`.
    known_regions: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "AU",
            "MY",
            "UK",
            "IND",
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

    # --- Governance (DOC-22) ------------------------------------------------
    governance_log_path: str = "eval/governance_log.jsonl"
    merge_review_queue_path: str = "eval/merge_review_queue.jsonl"

    @field_validator("known_regions", mode="before")
    @classmethod
    def _split_regions(cls, value: Any) -> Any:
        """
        Accept `KNOWN_REGIONS=AU,MY,UK,IND` as well as a JSON list.

        Codes are upper-cased so that a region typed as "my" in one place and
        "MY" in another does not become two graph partitions.
        """
        if isinstance(value, str):
            return [part.strip().upper() for part in value.split(",") if part.strip()]
        if isinstance(value, list | tuple):
            return [str(part).strip().upper() for part in value if str(part).strip()]
        return value

    @field_validator("known_regions", mode="after")
    @classmethod
    def _warn_on_unsafe_region_codes(cls, value: list[str]) -> list[str]:
        """
        Warn — loudly, but do not block — on region codes known to break the
        backend.

        On FalkorDB a region code becomes a graph name, and a graph named "IN"
        segfaults the server on the query behind every region-scoped read
        (Phase 0 spike, Finding 5). A warning rather than a hard failure
        because someone may already have data under that group_id and needs to
        be able to start the server to migrate it.
        """
        unsafe = [region for region in value if region.strip().upper() == "IN"]
        if unsafe:
            logger.warning(
                "KNOWN_REGIONS contains %r. On FalkorDB this becomes a graph name, and a "
                "graph named 'IN' crashes the server on region-scoped reads. Use 'IND' "
                "instead. See eval/extraction_spike/spike_results.md, Finding 5.",
                unsafe[0],
            )
        return value

    @property
    def resolved_embedding_provider(self) -> str:
        return self.embedding_provider or self.llm_provider

    @property
    def resolved_embedding_api_key(self) -> str:
        return self.embedding_api_key or self.llm_api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the singleton Settings instance."""
    settings = Settings()
    os.environ["SEMAPHORE_LIMIT"] = str(settings.semaphore_limit)
    return settings


# ---------------------------------------------------------------------------
# Graph driver (DOC-16)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _unavailable_cross_encoder_class() -> Any:
    """
    Build the stand-in reranker class on first use.

    It has to be a real `CrossEncoderClient` subclass — `GraphitiClients` is a
    Pydantic model that validates this field with `is_instance_of`, so a
    duck-typed object is rejected at construction. Defining it lazily keeps
    the graphiti-core import out of module scope, so `config` stays importable
    without the `graph` extra installed.
    """
    from graphiti_core.cross_encoder.client import CrossEncoderClient

    class UnavailableCrossEncoder(CrossEncoderClient):
        """
        Stands in for a reranker the current configuration cannot provide.

        Deferring the failure to call time rather than construction time is
        the point: the RRF search recipes this project uses never touch the
        cross-encoder, so a missing one must not stop the server from
        starting. If a cross-encoder recipe is later wired up without the
        credentials to back it, this says exactly that, instead of surfacing
        a bare "Missing credentials" from deep inside the OpenAI SDK.
        """

        def __init__(self, reason: str) -> None:
            self.reason = reason

        async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
            raise RuntimeError(
                f"Cross-encoder reranking was requested but is unavailable: {self.reason} "
                "Use an RRF or MMR search recipe, or configure a provider that supports "
                "reranking."
            )

    return UnavailableCrossEncoder


def UnavailableCrossEncoder(reason: str) -> Any:  # noqa: N802 - reads as a constructor
    return _unavailable_cross_encoder_class()(reason)


def build_graph_driver(settings: Settings | None = None) -> Any:
    """
    Construct the graph driver for the configured backend.

    Kept separate from `get_graphiti_client()` so the Phase 0 spike and the
    tests can point a driver at a scratch database without going through the
    process-wide singleton.
    """
    settings = settings or get_settings()

    if settings.graph_backend == "falkordb":
        from graphiti_core.driver.falkordb_driver import FalkorDriver

        return FalkorDriver(
            host=settings.falkordb_host,
            port=settings.falkordb_port,
            username=settings.falkordb_username,
            password=settings.falkordb_password,
            database=settings.falkordb_database,
        )

    from graphiti_core.driver.neo4j_driver import Neo4jDriver

    return Neo4jDriver(
        uri=settings.neo4j_uri,
        user=settings.neo4j_user,
        password=settings.neo4j_password,
    )


# ---------------------------------------------------------------------------
# LLM + embedder (DOC-32)
# ---------------------------------------------------------------------------


def build_llm_client(settings: Settings | None = None) -> Any:
    """
    Return a graphiti-core LLMClient for the configured provider.

    This is the client Graphiti uses internally for entity/relationship
    extraction. It is NOT the raw provider SDK — see `get_llm_client()`
    for that.
    """
    settings = settings or get_settings()
    provider = settings.llm_provider.lower()
    base_url = settings.llm_base_url or OPENAI_COMPATIBLE_BASE_URLS.get(provider)
    use_local_generic_client = provider in LOCAL_OPENAI_COMPATIBLE_PROVIDERS or _is_local_base_url(
        settings.llm_base_url
    )

    from graphiti_core.llm_client.config import LLMConfig

    if provider == "anthropic":
        from graphiti_core.llm_client.anthropic_client import AnthropicClient

        return AnthropicClient(
            config=LLMConfig(
                api_key=settings.resolved_llm_api_key,
                model=settings.llm_model,
                temperature=settings.llm_temperature,
            )
        )

    if provider == "gemini":
        import graphiti_core.llm_client.gemini_client as gemini_module
        from graphiti_core.llm_client.gemini_client import GeminiClient

        gemini_module.DEFAULT_SMALL_MODEL = settings.llm_model
        gemini_module.DEFAULT_MODEL = settings.llm_model

        client = GeminiClient(
            config=LLMConfig(
                api_key=settings.resolved_llm_api_key,
                model=settings.llm_model,
                temperature=settings.llm_temperature,
            )
        )
        client.small_model = settings.llm_model
        return client

    if provider == "groq":
        from graphiti_core.llm_client.groq_client import GroqClient

        return GroqClient(
            config=LLMConfig(
                api_key=settings.resolved_llm_api_key,
                model=settings.llm_model,
                temperature=settings.llm_temperature,
            )
        )

    if (
        provider == "openai"
        and not use_local_generic_client
        and settings.llm_structured_output_mode != "json_object"
    ):
        from graphiti_core.llm_client.openai_client import OpenAIClient

        return OpenAIClient(
            config=LLMConfig(
                api_key=settings.resolved_llm_api_key,
                model=settings.llm_model,
                base_url=settings.llm_base_url,
                temperature=settings.llm_temperature,
            )
        )

    # openrouter / nvidia_nim / deepseek / LM Studio / anything else OpenAI-compatible.
    from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient

    if base_url is None:
        raise ValueError(
            f"LLM_PROVIDER={settings.llm_provider!r} is not a known provider and no "
            "LLM_BASE_URL was set. Set LLM_BASE_URL to the provider's OpenAI-compatible "
            "endpoint, or use one of: "
            f"{', '.join(sorted({'openai', 'anthropic', 'gemini', 'groq', *OPENAI_COMPATIBLE_BASE_URLS}))}."
        )

    # Which structured-output mode to ask for. Measured during the Phase 0
    # spike against OpenRouter, one episode per combination:
    #
    #   gemini-2.5-flash-lite  json_schema   OK — 7 entities, 7 facts
    #   gemini-2.5-flash-lite  json_object   FAIL ValidationError (EdgeDuplicate)
    #   gpt-5-nano             json_schema   FAIL 400 invalid_json_schema
    #   gpt-5-nano             json_object   FAIL ValidationError (ExtractedEntities)
    #   deepseek-v4-flash      json_object   FAIL nested attributes rejected by FalkorDB
    #
    # So `json_schema` is the default: constrained decoding is what keeps
    # extraction parseable, and `json_object` — where graphiti injects the
    # schema into the prompt instead — produced malformed output on every model
    # tried. That is implementation plan §8.2 point 4 in miniature, and it is
    # the opposite of an optimisation: it is the only mode that works.
    #
    # The exception is OpenAI-family models behind a passthrough provider.
    # `OpenAIGenericClient` builds its response_format schema without emitting
    # `additionalProperties: false`, which OpenAI's strict mode requires:
    #
    #   Invalid schema for response_format 'ExtractedEntities': In context=(),
    #   'additionalProperties' is required to be supplied and to be false.
    #
    # There is no mode that works for those models through this client; use a
    # non-OpenAI model, or the direct `openai` provider (which takes the
    # OpenAIClient path above and generates a proper strict schema).
    #
    # Local LM Studio models support `json_schema` on `/v1/chat/completions`
    # and reject `json_object` with `response_format.type must be json_schema
    # or text`. We therefore pin local LM Studio endpoints to `json_schema`
    # even if the environment is misconfigured. Direct DeepSeek still uses
    # `json_object` because it does not implement `json_schema` at all.
    # LLM_STRUCTURED_OUTPUT_MODE overrides the non-local choice.
    llm_config = LLMConfig(
        api_key=settings.resolved_llm_api_key,
        model=settings.llm_model,
        base_url=base_url,
        temperature=settings.llm_temperature,
    )

    if use_local_generic_client:
        # Local models are called at temperature=0 (deterministic decoding), so
        # OpenAIGenericClient's default retry -- resend the identical request
        # after a backoff -- is a poor fit: a truncated/malformed response from
        # a runaway generation tends to reproduce the same way on retry, so the
        # backoff mostly burns wall-clock time instead of fixing anything.
        # LocalOpenAIGenericClient caps max_tokens and retries with a corrective
        # instruction instead. See llm_client.py for the full rationale.
        from knowledge_engine.llm_client import build_local_openai_generic_client

        structured_output_mode = "json_schema"
        return build_local_openai_generic_client(
            config=llm_config, structured_output_mode=structured_output_mode
        )

    structured_output_mode = settings.llm_structured_output_mode or (
        "json_object" if provider == "deepseek" else "json_schema"
    )

    return OpenAIGenericClient(
        config=llm_config,
        structured_output_mode=structured_output_mode,
    )


def build_embedder(settings: Settings | None = None) -> Any:
    """
    Return a graphiti-core EmbedderClient.

    Graphiti cannot search without an embedder, and its default
    (`OpenAIEmbedder()`) silently reads OPENAI_API_KEY — which produces a
    confusing auth error when the project is configured for another provider.
    Always build one explicitly.
    """
    settings = settings or get_settings()
    provider = settings.resolved_embedding_provider.lower()

    if provider == "gemini":
        from graphiti_core.embedder.gemini import GeminiEmbedder, GeminiEmbedderConfig

        return GeminiEmbedder(
            config=GeminiEmbedderConfig(
                api_key=settings.resolved_embedding_api_key,
                embedding_model=settings.embedding_model,
                embedding_dim=settings.embedding_dim,
            )
        )

    if provider in {"anthropic", "groq"}:
        raise ValueError(
            f"EMBEDDING_PROVIDER resolved to {provider!r}, which has no embeddings API. "
            "Set EMBEDDING_PROVIDER (and EMBEDDING_API_KEY) to a provider that does — "
            "'openai', 'gemini', or 'voyage'."
        )

    if provider == "voyage":
        from graphiti_core.embedder.voyage import VoyageAIEmbedder, VoyageAIEmbedderConfig

        return VoyageAIEmbedder(
            config=VoyageAIEmbedderConfig(
                api_key=settings.resolved_embedding_api_key,
                embedding_model=settings.embedding_model,
                embedding_dim=settings.embedding_dim,
            )
        )

    from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig

    base_url = settings.embedding_base_url or OPENAI_COMPATIBLE_BASE_URLS.get(provider)
    return OpenAIEmbedder(
        config=OpenAIEmbedderConfig(
            api_key=settings.resolved_embedding_api_key,
            embedding_model=settings.embedding_model,
            embedding_dim=settings.embedding_dim,
            base_url=base_url,
        )
    )


def build_cross_encoder(settings: Settings | None = None) -> Any:
    """
    Return a graphiti-core CrossEncoderClient.

    Must be passed explicitly. Graphiti's default is `OpenAIRerankerClient()`,
    whose constructor builds an `AsyncOpenAI()` with no arguments and raises
    `OpenAIError: Missing credentials` unless OPENAI_API_KEY happens to be in
    the environment. That fires inside `Graphiti.__init__`, so with any
    non-OpenAI provider configured the client cannot even be constructed —
    the failure has nothing to do with reranking and the message says nothing
    about it.

    The cross-encoder is only consulted by the `*_CROSS_ENCODER` search
    recipes. `mcp/handlers.py` uses the RRF recipes throughout, so on the
    current code path this object is constructed and never called.
    """
    settings = settings or get_settings()
    provider = settings.llm_provider.lower()
    base_url = settings.llm_base_url or OPENAI_COMPATIBLE_BASE_URLS.get(provider)
    use_local_generic_client = provider in LOCAL_OPENAI_COMPATIBLE_PROVIDERS or _is_local_base_url(
        settings.llm_base_url
    )

    if provider == "gemini":
        from graphiti_core.cross_encoder.gemini_reranker_client import GeminiRerankerClient
        from graphiti_core.llm_client.config import LLMConfig

        return GeminiRerankerClient(
            config=LLMConfig(
                api_key=settings.llm_api_key,
                model=settings.llm_model,
                temperature=settings.llm_temperature,
            )
        )

    if use_local_generic_client:
        return UnavailableCrossEncoder(
            "Local OpenAI-compatible providers do not reliably support the logprobs-based "
            "reranker Graphiti uses for cross-encoder search."
        )

    if not settings.llm_api_key:
        return UnavailableCrossEncoder(
            "No LLM_API_KEY is configured, so no reranker could be built."
        )

    if provider not in {"openai", *OPENAI_COMPATIBLE_BASE_URLS} and base_url is None:
        # Anthropic and Groq have no logprobs-capable OpenAI-compatible
        # endpoint for this reranker, and graphiti ships no client for them.
        return UnavailableCrossEncoder(
            f"graphiti-core has no cross-encoder implementation for provider "
            f"{settings.llm_provider!r}."
        )

    from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
    from graphiti_core.llm_client.config import LLMConfig

    return OpenAIRerankerClient(
        config=LLMConfig(
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            base_url=base_url,
            temperature=settings.llm_temperature,
        )
    )


def build_graphiti_client(settings: Settings | None = None) -> Any:
    """
    Construct a fresh Graphiti client. Prefer `get_graphiti_client()` in
    application code; this exists for tests and the Phase 0 spike, which need
    to build clients with substituted components.
    """
    settings = settings or get_settings()

    from graphiti_core import Graphiti

    return Graphiti(
        graph_driver=build_graph_driver(settings),
        llm_client=build_llm_client(settings),
        embedder=build_embedder(settings),
        cross_encoder=build_cross_encoder(settings),
    )


async def ensure_indices(graphiti: Any) -> None:
    """
    Make the graph's indices ready, exactly once and without racing.

    Hybrid search's BM25 leg depends on full-text indices that do not exist
    in a fresh database, so this has to run before the first query. But it
    cannot simply be called:

    `FalkorDriver.__init__` checks for a running event loop and, if it finds
    one, schedules `build_indices_and_constraints()` as a fire-and-forget
    task (falkordb_driver.py, ~line 180). Building the client inside an async
    lifespan therefore *already* has an index build in flight. Calling
    `build_indices_and_constraints()` again immediately runs a second set of
    CREATE INDEX statements concurrently over the same async Redis
    connection, which interleaves the protocol and drops it:

        ERROR graphiti_core.driver.falkordb_driver: Error executing FalkorDB
        query: Connection closed by server.  CREATE INDEX FOR (n:Entity) ...

    So: await the driver's own task first, and only then run the idempotent
    explicit build to cover the case where no task was scheduled (a driver
    constructed outside a loop).
    """
    init_task = getattr(graphiti.driver, "_init_task", None)
    if init_task is not None:
        with suppress(Exception):
            await init_task
    await graphiti.build_indices_and_constraints()


@lru_cache(maxsize=1)
def get_graphiti_client() -> Any:
    """
    Return the singleton Graphiti client connected to the configured backend.

    Called by: ingestion/pipeline.py, mcp/server.py, retrieval/search.py

    Note: this only constructs the client. `await client.build_indices_and_constraints()`
    must be run once against a fresh database before search will return
    anything — the MCP server does this at startup.
    """
    return build_graphiti_client()


@lru_cache(maxsize=1)
def get_llm_client() -> Any:
    """
    Return the singleton raw provider SDK client for direct LLM calls that do
    NOT go through Graphiti — currently only contextual blurb generation.

    Called by: ingestion/blurbs/__init__.py
    """
    settings = get_settings()
    provider = settings.llm_provider.lower()

    if provider == "anthropic":
        import anthropic

        return anthropic.AsyncAnthropic(api_key=settings.llm_api_key)

    import openai

    base_url = settings.llm_base_url or OPENAI_COMPATIBLE_BASE_URLS.get(provider)
    # AsyncOpenAI refuses to construct with an empty api_key, which would turn a
    # missing-credentials config error into an import-time crash for callers
    # that only wanted to build the object. Let the 401 happen at call time,
    # where it is attributable.
    return openai.AsyncOpenAI(
        api_key=settings.resolved_llm_api_key or "missing-api-key",
        base_url=base_url,
    )
