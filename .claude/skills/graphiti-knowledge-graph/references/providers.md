# LLM, Embedder, and Reranker Provider Setup

Graphiti needs an LLM client (extraction, deduplication, summaries) and an embedder client (semantic search). A reranker/cross-encoder is optional and only used by cross-encoder search recipes. Graphiti works best with providers that support genuine structured output (OpenAI, Anthropic, Gemini) — smaller or local models are noticeably less reliable at emitting schema-conformant JSON, which surfaces as extraction failures, not a soft degradation.

## OpenAI (default — no extra config needed)

```python
from graphiti_core import Graphiti
graphiti = Graphiti("bolt://localhost:7687", "neo4j", "password")  # uses OPENAI_API_KEY from env
```

## Anthropic

```python
# pip install "graphiti-core[anthropic]"
from graphiti_core import Graphiti
from graphiti_core.llm_client.anthropic_client import AnthropicClient
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig  # Anthropic has no embedding API — pair with an embedder

graphiti = Graphiti(
    "bolt://localhost:7687", "neo4j", "password",
    llm_client=AnthropicClient(config=LLMConfig(api_key="<key>", model="claude-...")),
    embedder=OpenAIEmbedder(config=OpenAIEmbedderConfig(api_key="<openai-key>")),
)
```

## Google Gemini (LLM + embedder + reranker, all from one provider)

```python
# pip install "graphiti-core[google-genai]"
from graphiti_core import Graphiti
from graphiti_core.llm_client.gemini_client import GeminiClient, LLMConfig
from graphiti_core.embedder.gemini import GeminiEmbedder, GeminiEmbedderConfig
from graphiti_core.cross_encoder.gemini_reranker_client import GeminiRerankerClient

api_key = "<your-google-api-key>"
graphiti = Graphiti(
    "bolt://localhost:7687", "neo4j", "password",
    llm_client=GeminiClient(config=LLMConfig(api_key=api_key, model="gemini-2.0-flash")),
    embedder=GeminiEmbedder(config=GeminiEmbedderConfig(api_key=api_key, embedding_model="embedding-001")),
    cross_encoder=GeminiRerankerClient(config=LLMConfig(api_key=api_key, model="gemini-2.5-flash-lite")),
)
```
The Gemini reranker defaults to `gemini-2.5-flash-lite` — chosen specifically for cheap, low-latency boolean relevance classification (it reuses log-probabilities the same way the OpenAI reranker does).

## Azure OpenAI

```python
from openai import AsyncOpenAI
from graphiti_core import Graphiti
from graphiti_core.llm_client.azure_openai_client import AzureOpenAILLMClient
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.embedder.azure_openai import AzureOpenAIEmbedderClient

azure_client = AsyncOpenAI(
    base_url="https://your-resource-name.openai.azure.com/openai/v1/",
    api_key="your-api-key",
)
llm_client = AzureOpenAILLMClient(azure_client=azure_client, config=LLMConfig(model="gpt-5-mini", small_model="gpt-5-mini"))
embedder_client = AzureOpenAIEmbedderClient(azure_client=azure_client, model="text-embedding-3-small")

graphiti = Graphiti("bolt://localhost:7687", "neo4j", "password", llm_client=llm_client, embedder=embedder_client)
```
The `model`/`embedding_model` values must match your Azure **deployment names**, not the underlying model family name.

## OpenAI-compatible / local models (Ollama, vLLM, DeepSeek, OpenRouter, etc.)

Use `OpenAIGenericClient`, not `OpenAIClient` — it's tuned for local/compatible endpoints (16K default max tokens vs 8K, handles structured outputs across compatible providers):

```python
from graphiti_core import Graphiti
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient

llm_config = LLMConfig(
    api_key="ollama",  # placeholder — Ollama doesn't check it
    model="deepseek-r1:7b", small_model="deepseek-r1:7b",
    base_url="http://localhost:11434/v1",
)
llm_client = OpenAIGenericClient(config=llm_config)

graphiti = Graphiti(
    "bolt://localhost:7687", "neo4j", "password",
    llm_client=llm_client,
    embedder=OpenAIEmbedder(config=OpenAIEmbedderConfig(
        api_key="ollama", embedding_model="nomic-embed-text", embedding_dim=768,
        base_url="http://localhost:11434/v1",
    )),
    cross_encoder=OpenAIRerankerClient(client=llm_client, config=llm_config),
)
```

For a different OpenAI-compatible host (DeepSeek, Together, OpenRouter, Fireworks, ...), swap `base_url`, `api_key`, and `model` accordingly — the client class stays `OpenAIGenericClient`.

**`structured_output_mode` on `OpenAIGenericClient`:**
- `"json_schema"` (default) — native structured output via `response_format`; best on models/providers that genuinely enforce the schema
- `"json_object"` — plain-JSON mode with the schema injected into the prompt instead; use this when a provider *accepts* a `json_schema` request but doesn't actually constrain output to it (more reliable in that specific failure case, even though it sounds like the "weaker" option)

Markdown code-fence-wrapped JSON (` ```json ... ``` `) is stripped automatically, so that specific local-model quirk isn't something you need to handle yourself.

## Concurrency: `SEMAPHORE_LIMIT`

Ingestion defaults to low concurrency (`SEMAPHORE_LIMIT=10`) specifically to avoid `429` rate-limit errors — raise it if your provider tier allows more throughput, lower it if you're hitting rate limits. This is a single env var, not a per-call parameter:

```bash
export SEMAPHORE_LIMIT=10
```

Rough starting points (confirm against your actual provider tier/dashboard, these shift over time):
- OpenAI Tier 1 (free): `1-2` · Tier 2: `5-8` · Tier 3: `10-15` · Tier 4: `20-50`
- Anthropic default tier: `5-8` · high tier: `15-30`
- Local (Ollama/vLLM/etc.): `1-5`, hardware-dependent — watch CPU/GPU usage, not just error logs

Each episode triggers *multiple* LLM calls (extraction, deduplication, summarization), so the effective concurrent-request count is a multiple of `SEMAPHORE_LIMIT`, not equal to it — leave headroom rather than setting it right at your provider's stated limit.
