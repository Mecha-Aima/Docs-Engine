"""
llm_client.py
==============
LLM client adaptation for locally-served models (DOC-32 follow-up).

graphiti-core's `OpenAIGenericClient` retries a failed call (empty response,
truncated/malformed JSON) by resending the *identical* request after an
exponential backoff (`client.py`'s `_generate_response_with_retry`, via
`tenacity`). That's the right behavior for a remote API, where such failures
are usually transient (network blip, momentary rate limit, brief server
overload) and a plain retry genuinely fixes them.

It's a poor fit for a local model called at temperature=0 (deterministic
decoding): when the model gets stuck in a runaway/repetitive generation for a
specific prompt, resending that exact same prompt tends to reproduce the same
failure, so the backoff-and-retry mostly burns wall-clock time (waits growing
to 120s per attempt, `wait_random_exponential(multiplier=10, min=5, max=120)`)
rather than fixing anything. Observed directly against qwen2.5-7b-instruct-1m:
one entity-dense segment ran the token count up to the 16384 ceiling
(`DEFAULT_MAX_TOKENS`), got cut off mid-JSON, failed to parse, and the retry
loop turned one call into a 442s outlier.

`LocalOpenAIGenericClient` addresses this at the two points we actually
control without patching the vendored library:
  1. Caps `max_tokens` well below the 16384 upstream default. Our per-segment
     extraction schemas never legitimately need that much output; a call that
     wants more is a runaway generation, not real work, so capping it bounds
     the worst case.
  2. On a truncated/malformed response, retries with a corrective instruction
     appended to the prompt (same pattern already used in
     `ingestion/blurbs/blurb_generator.py`'s repair retry) instead of resending
     the identical request, since only a *different* prompt has a real chance
     of producing a different result at temperature=0.
"""

from __future__ import annotations

import json
import logging
from typing import Any, cast

from pydantic import BaseModel

logger = logging.getLogger(__name__)

# Our schemas (entity/edge extraction, attribute extraction, summaries) never
# legitimately need anywhere near the 16384 upstream default on segments this
# small. A call that wants more than this is a runaway generation, not real
# work -- capping it here bounds how expensive a single stuck call can get.
LOCAL_MAX_TOKENS = 6144
LOCAL_MAX_ATTEMPTS = 3


def build_local_openai_generic_client(*, config: Any, structured_output_mode: str) -> Any:
    """
    Construct the local-model-adapted OpenAIGenericClient subclass.

    Imports graphiti_core lazily so this module stays importable without the
    `graph` extra installed, matching the rest of config.py's lazy-import
    convention.
    """
    from graphiti_core.llm_client.config import ModelSize
    from graphiti_core.llm_client.errors import EmptyResponseError
    from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient

    class LocalOpenAIGenericClient(OpenAIGenericClient):
        """OpenAIGenericClient with retry behavior adapted for local models."""

        async def _generate_response(
            self,
            messages: list[Any],
            response_model: type[BaseModel] | None = None,
            max_tokens: int = LOCAL_MAX_TOKENS,
            model_size: ModelSize = ModelSize.medium,
        ) -> dict[str, Any]:
            bounded_max_tokens = min(max_tokens, LOCAL_MAX_TOKENS)
            last_error: Exception | None = None
            # Retry on a copy so the caller's messages are never mutated.
            attempt_messages = list(messages)

            for attempt in range(LOCAL_MAX_ATTEMPTS):
                try:
                    return await super()._generate_response(
                        attempt_messages, response_model, bounded_max_tokens, model_size
                    )
                except (json.JSONDecodeError, EmptyResponseError) as exc:
                    last_error = exc
                    logger.warning(
                        "[LocalOpenAIGenericClient] Malformed/truncated response on "
                        "attempt %s/%s (%s); retrying with a corrective instruction "
                        "instead of resending the identical prompt.",
                        attempt + 1,
                        LOCAL_MAX_ATTEMPTS,
                        exc,
                    )
                    if attempt < LOCAL_MAX_ATTEMPTS - 1 and messages:
                        attempt_messages[-1] = messages[-1].model_copy(
                            update={
                                "content": messages[-1].content
                                + "\n\nIMPORTANT: your previous response was malformed or too "
                                "long. Respond with ONLY the required JSON object, as "
                                "concisely as possible, and do not repeat yourself."
                            }
                        )

            raise RuntimeError(
                f"Local model produced a malformed/truncated response after "
                f"{LOCAL_MAX_ATTEMPTS} attempts: {last_error}"
            )

    return LocalOpenAIGenericClient(
        config=config,
        max_tokens=LOCAL_MAX_TOKENS,
        structured_output_mode=cast(Any, structured_output_mode),
    )
