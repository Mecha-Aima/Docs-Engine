"""
eval/openrouter_client.py — eval-only provider override
=======================================================

Builds a `Graphiti` client that runs LLM extraction, embeddings, and reranking
on OpenRouter free models, so retrieval can be evaluated without an
`OPENAI_API_KEY` and without spending anything.

This is NOT production wiring. `config.py` returns `Graphiti(graph_driver=...)`
with no llm_client/embedder/cross_encoder, so Graphiti falls back to OpenAI
defaults reading `OPENAI_API_KEY`. Wiring `LLM_PROVIDER` into `config.py`
properly is DOC-32's job. This file exists so Epic 3 can be evaluated before
DOC-32 lands, without touching the highest-conflict file in the repo.

Reads `LLM_API_KEY` from `.env` via the existing Settings object.

Why each override exists
------------------------
- **Embedder**: the openai SDK sends `encoding_format="base64"` by default,
  which Nvidia embeddings on OpenRouter reject with a 400. `FloatEmbedder`
  forces `float`.
- **Dimension**: the free embedding model returns 2048 dims but Graphiti's
  `EmbedderConfig.embedding_dim` defaults to 1024 and truncates. The dimension
  is baked into stored vectors — changing the embedding model later means
  changing this number *and* wiping the graph.
- **Cross-encoder**: `OpenAIRerankerClient` fires one chat completion *per
  candidate passage* and depends on `logit_bias` + `logprobs`, which free
  OpenRouter models do not reliably honour. Eval uses RRF reranking instead,
  so no cross-encoder is needed — but Graphiti constructs one eagerly, so a
  no-op stands in to keep it from reaching for `OPENAI_API_KEY`.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from graphiti_core import Graphiti  # noqa: E402
from graphiti_core.cross_encoder.client import CrossEncoderClient  # noqa: E402
from graphiti_core.driver.falkordb_driver import FalkorDriver  # noqa: E402
from graphiti_core.embedder.openai import (  # noqa: E402
    OpenAIEmbedder,
    OpenAIEmbedderConfig,
)
from graphiti_core.llm_client.config import LLMConfig  # noqa: E402
from graphiti_core.llm_client.openai_client import OpenAIClient  # noqa: E402

from knowledge_engine.config import get_settings  # noqa: E402

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

_PLACEHOLDERS = {"", "your_api_key_here", "sk-or-v1-your-key-here", "changeme"}


def resolve_api_key() -> str:
    """Read `LLM_API_KEY`, working around a config.py precedence bug.

    `config.py` declares `env_file=(".env", "infra/.env.example")`. In
    pydantic-settings the *last* file wins, so the committed placeholder in
    `infra/.env.example` silently overrides the real key in `.env` — the key
    loads as `your_api_key_here` and every call 401s.

    Fixing that ordering belongs to DOC-16/DOC-32, who own `config.py`; Epic 3
    must not touch it. So eval reads `.env` directly, and only falls back to
    Settings when that yields nothing.
    """
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            if key.strip().upper() == "LLM_API_KEY":
                value = value.strip().strip("'\"")
                if value not in _PLACEHOLDERS:
                    return value

    value = str(getattr(get_settings(), "llm_api_key", "") or "").strip()
    if value in _PLACEHOLDERS:
        raise RuntimeError(
            "LLM_API_KEY resolves to a placeholder. Set a real key in .env "
            "(note: infra/.env.example currently shadows it — see resolve_api_key)."
        )
    return value

# Free chat model. Must honour response_format: json_schema — Graphiti's
# extraction pipeline requires structured output. Verified against the live API:
# of the 14 free models, only 4 advertise structured_outputs, and of those
# `nvidia/nemotron-nano-9b-v2:free` returns null content. Slugs go stale —
# `deepseek/deepseek-chat-v3.1:free` now 404s ("available for free" ended).
DEFAULT_CHAT_MODEL = "nvidia/nemotron-3-super-120b-a12b:free"

# Fallbacks, in order, if the default is rate-limited (429) or retired (404).
FALLBACK_CHAT_MODELS = (
    "openai/gpt-oss-20b:free",
    "google/gemma-4-26b-a4b-it:free",
    "deepseek/deepseek-v4-flash",  # paid, ~$0.08/1M — cents for this dataset
)

# Free embedding model. Not listed by /api/v1/models — the `:free` suffix is
# required; the bare id 404s. Returns 2048 dims, but FalkorDB's vector index
# was initialised with Graphiti's default of 1024 dims — truncate to match.
# If you wipe the graph and want full 2048-dim precision, change this to 2048
# AND rebuild indices from scratch (build_indices_and_constraints()).
DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3-embed-1b:free"
DEFAULT_EMBEDDING_DIM = 1024


class FloatEmbedder(OpenAIEmbedder):
    """OpenAIEmbedder that forces `encoding_format="float"`.

    The openai SDK defaults to base64, which the Nvidia embedding endpoint
    rejects with a 400.
    """

    async def create(
        self, input_data: str | list[str] | Iterable[int] | Iterable[Iterable[int]]
    ) -> list[float]:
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
        return [e.embedding[: self.config.embedding_dim] for e in result.data]


class NoOpCrossEncoder(CrossEncoderClient):
    """Returns passages unranked.

    Graphiti builds a cross-encoder eagerly in `Graphiti.__init__` even when no
    search config uses one; the default reaches for `OPENAI_API_KEY`. Eval uses
    RRF, so nothing should call `rank()` — if something does, the neutral
    ordering makes that visible rather than silently costing money.
    """

    async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
        return [(p, 1.0) for p in passages]


def build_openrouter_graphiti(
    chat_model: str = DEFAULT_CHAT_MODEL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    embedding_dim: int = DEFAULT_EMBEDDING_DIM,
    database: str | None = None,
) -> Graphiti:
    """Build a Graphiti client backed by FalkorDB and OpenRouter free models."""
    settings = get_settings()
    api_key = resolve_api_key()

    llm_config = LLMConfig(
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        model=chat_model,
        small_model=chat_model,
    )

    embedder = FloatEmbedder(
        config=OpenAIEmbedderConfig(
            api_key=api_key,
            base_url=OPENROUTER_BASE_URL,
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
        )
    )

    driver = FalkorDriver(
        host=settings.falkordb_host,
        port=settings.falkordb_port,
        database=database or settings.falkordb_database,
    )

    return Graphiti(
        graph_driver=driver,
        llm_client=OpenAIClient(config=llm_config),
        embedder=embedder,
        cross_encoder=NoOpCrossEncoder(),
    )


async def _smoke() -> int:
    """Verify chat + embeddings reach OpenRouter before anything expensive runs."""
    from openai import AsyncOpenAI

    settings = get_settings()
    client = AsyncOpenAI(api_key=resolve_api_key(), base_url=OPENROUTER_BASE_URL)

    failures = 0

    print(f"chat model      : {DEFAULT_CHAT_MODEL}")
    try:
        chat: Any = await client.chat.completions.create(
            model=DEFAULT_CHAT_MODEL,
            messages=[{"role": "user", "content": "Reply with the single word: ok"}],
            max_tokens=5,
        )
        print(f"  -> OK  {chat.choices[0].message.content!r}")
    except Exception as exc:
        failures += 1
        print(f"  -> FAIL  {type(exc).__name__}: {exc}")

    print(f"embedding model : {DEFAULT_EMBEDDING_MODEL}")
    try:
        emb: Any = await client.embeddings.create(
            model=DEFAULT_EMBEDDING_MODEL,
            input=["hello world"],
            encoding_format="float",
        )
        dim = len(emb.data[0].embedding)
        print(f"  -> OK  {dim} dims (truncated to {DEFAULT_EMBEDDING_DIM})")
        if dim < DEFAULT_EMBEDDING_DIM:
            print(f"  -> WARN  model returns {dim} < configured {DEFAULT_EMBEDDING_DIM}")
    except Exception as exc:
        failures += 1
        print(f"  -> FAIL  {type(exc).__name__}: {exc}")

    print("falkordb driver :")
    try:
        build_openrouter_graphiti()
        print("  -> OK  Graphiti client constructed")
    except Exception as exc:
        failures += 1
        print(f"  -> FAIL  {type(exc).__name__}: {exc}")

    return failures


if __name__ == "__main__":
    import asyncio

    sys.exit(1 if asyncio.run(_smoke()) else 0)
