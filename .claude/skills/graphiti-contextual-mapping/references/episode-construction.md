# Episode Construction — Full Reference

## What an episode is

An episode is a single data-ingestion event, and it is itself a node in the graph. Any entity Graphiti identifies while processing the episode is linked back to it via a `MENTIONS` edge — this is the provenance mechanism: every derived entity and fact traces back to the episode(s) that produced it, and every episode traces back to whatever raw source you fed in.

## `text` episodes

Unstructured prose — an article, a document chunk, a paragraph.

```python
await graphiti.add_episode(
    name="tech_innovation_article",
    episode_body=(
        "MIT researchers have unveiled 'ClimateNet', an AI system capable of predicting "
        "climate patterns with unprecedented accuracy. Early tests show it can forecast "
        "major weather events up to three weeks in advance."
    ),
    source=EpisodeType.text,
    source_description="Technology magazine article",
    reference_time=datetime(2023, 11, 15, 9, 30),
)
```

## `message` episodes

Conversational turns. The body must be structured as `{role/name}: {message}` pairs — this format is how Graphiti parses out who said what.

```python
await graphiti.add_episode(
    name="Customer_Support_Interaction_1",
    episode_body=(
        "Customer: Hi, I'm having trouble with my shoes. The sole is coming off after "
        "only 2 months of use.\n"
        "Support: I'm sorry to hear that. Can you please provide your order number?"
    ),
    source=EpisodeType.message,
    source_description="Customer support chat",
    reference_time=datetime(2024, 3, 15, 14, 45),
)
```

## `json` episodes

Structured data. `episode_body` must be a JSON **string** (`json.dumps(...)`), not a dict — passing a dict directly is a common mistake that fails at the API boundary.

```python
import json
product_data = {
    "id": "PROD001", "name": "Men's SuperLight Wool Runners",
    "color": "Dark Grey", "price": 125.00, "in_stock": True,
    "last_updated": "2024-03-15T10:30:00Z",
}
await graphiti.add_episode(
    name="Product Update - PROD001",
    episode_body=json.dumps(product_data),
    source=EpisodeType.json,
    source_description="Product catalog update",
    reference_time=datetime.now(),
)
```

JSON can nest arbitrarily, but keep individual documents compact — they must fit within your LLM's context window at extraction time, same as any other episode. For a large export (hundreds of records in one file), don't submit it as one episode; split into one episode per record and treat each the same way you'd treat a text chunk.

## `add_episode_bulk` and `RawEpisode`

```python
from graphiti_core.utils.bulk_utils import RawEpisode

bulk_episodes = [
    RawEpisode(
        name=f"Product Update - {product['id']}",
        content=json.dumps(product),
        source=EpisodeType.json,
        source_description="Product catalog update",
        reference_time=datetime.now(),
    )
    for product in product_data_list
]
await graphiti.add_episode_bulk(bulk_episodes)
```

`RawEpisode` uses `content=` where `add_episode` uses `episode_body=` — a small but real API difference, not a typo if you see both in different code paths.

**Hard constraint:** the bulk pipeline does not perform edge invalidation. This makes `add_episode_bulk` correct for populating an empty graph or ingesting data with no temporal-supersession requirement, and *incorrect* for incrementally adding documents meant to update/correct existing facts — those need `add_episode`, called per-item (optionally with your own concurrency management respecting `SEMAPHORE_LIMIT`), so each one goes through the resolution/invalidation path.

## Choosing `name` and `source_description` deliberately

Both are free-text, but they're not decorative:

- `name` — should be unique and traceable enough that you can find "which episode produced this fact" later. A pattern like `f"{doc_id}_chunk_{i}"` or `f"{region}_{lifecycle_stage}_{doc_id}_{section}"` is far more useful during debugging than `"chunk_1"`, `"chunk_2"`.
- `source_description` — a short human-readable description of *what kind of thing* this episode is (`"podcast transcript"`, `"UK GL specification"`, `"customer support chat"`). This becomes part of the provenance trail attached to every fact extracted from the episode — vague descriptions here make "where did this fact come from" a much weaker answer later.

## `reference_time` — the field people get wrong

`reference_time` is when the *content* is from — not when you're running the ingestion script. Setting it to `datetime.now()` for historical documents silently breaks temporal correctness: point-in-time queries and supersession ordering both depend on this field reflecting real-world dates, not ingestion dates. If a document has a clear publication/effective date, use it. If it genuinely doesn't, that's the one case `datetime.now()` is defensible — but check first.
