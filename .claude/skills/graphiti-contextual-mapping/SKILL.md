---
name: graphiti-contextual-mapping
description: 'Turn documents, conversations, or structured records into well-formed episodes for ingestion into Graphiti (graphiti-core), the temporal graph engine. Use this whenever the user is chunking documents, writing contextual-retrieval blurbs, tagging provenance/metadata (source, region, timestamp, lifecycle stage), calling add_episode/add_episode_bulk, or designing an ingestion pipeline that feeds a Graphiti-backed knowledge graph from PDFs, Word files, spreadsheets, Markdown, or JSON — even if they don''t say "Graphiti" or "episode" explicitly and just describe getting documents into a knowledge graph. Covers the full ingestion surface: episode types, chunking strategy, contextual retrieval, bulk loading, and provenance tagging.'
---

# Graphiti — Contextual Mapping (Ingestion)

This skill covers the **bridge between raw documents and Graphiti's graph**: chunking, contextual blurbs, metadata tagging, and episode construction. It's one of three companion skills — pair it with `graphiti-knowledge-graph` for what the graph should look like once ingested, and `graphiti-retrieval` for querying it back out.

## The one thing to understand before writing any ingestion code

**Graphiti is not a document parser, and it will not fix bad chunks for you.** Its design center is *episodic* data — conversational turns, events, structured logs — short, self-contained pieces of information. Feed it raw, character-count-chunked PDF text and you will get a measurably worse graph: entities half-described, relationships missing context, more noise in extraction. This isn't a minor tuning knob; it's the difference between a system that works and one that doesn't, for document-shaped input. Everything below exists to bridge that gap — Graphiti's graph/temporal/retrieval/MCP layers are reused wholesale, but the ingestion and chunking layer is something you build.

## Setup recap

```bash
pip install graphiti-core
```
```python
from graphiti_core import Graphiti
from graphiti_core.nodes import EpisodeType

graphiti = Graphiti("bolt://localhost:7687", "neo4j", "password")
await graphiti.build_indices_and_constraints()
```
Full provider/database setup is in the `graphiti-knowledge-graph` skill's `references/providers.md` — this skill assumes a working `Graphiti` client and focuses on what you feed it.

## Episode types

Every unit of ingested content is an **episode** — itself a node, related to whatever entities it mentions via `MENTIONS` edges. Three types:

| Type | Use for |
|---|---|
| `EpisodeType.text` | Unstructured prose — a document chunk, an article, a paragraph |
| `EpisodeType.message` | Conversational turns, formatted as `speaker: message` |
| `EpisodeType.json` | Structured data — a JSON string (not a dict — `json.dumps()` it first) |

```python
await graphiti.add_episode(
    name="tech_innovation_article",
    episode_body="MIT researchers have unveiled 'ClimateNet', an AI system capable of "
                 "predicting climate patterns with unprecedented accuracy...",
    source=EpisodeType.text,
    source_description="Technology magazine article",
    reference_time=datetime(2023, 11, 15, 9, 30),  # when the content is FROM, not when you're ingesting it
)
```

`reference_time` is not a formality — it's what makes temporal fact invalidation and point-in-time queries correct (see `graphiti-knowledge-graph`). Always set it to the document's actual date, never `datetime.now()`, unless the content genuinely has no better timestamp.

## Chunking: split on structure, not character count

Naive fixed-size chunking produces chunks missing surrounding context — a table split mid-row, a clause severed from the sentence that qualifies it. Split on the document's own structural boundaries instead: headings, section breaks, table boundaries, figure/caption pairs. Keep tables intact as single units where possible rather than splitting them across chunks — a partial table is close to useless for extraction.

If you're parsing enterprise documents (PDF, Word with embedded tables/images, PowerPoint), a structure-preserving parser matters more than the chunking algorithm itself — a parser that flattens everything to plain text has already thrown away the boundaries you'd want to chunk on. **Docling** (open-source, IBM Research) is a strong fit here: it distinguishes native text, scanned pages, tables, and images, and preserves layout/reading order rather than flattening. Segment its structured output at paragraph/section granularity using its own layout boundaries, not arbitrary character counts.

Full chunk-sizing guidance, algorithm details, and alternative chunking libraries are in `references/chunking-and-contextual-retrieval.md`.

## Contextual retrieval: the technique that actually fixes extraction quality

For each chunk, generate a short (one-to-two sentence) LLM-written blurb that situates the chunk within its source document, and **prepend it to the chunk before it becomes an episode.** This is the documented fix for the "Graphiti isn't a document parser" problem above, and it's cheap: a small model, a short prompt, done once per chunk.

```python
async def generate_chunk_context(chunk: str, full_document: str, llm_client) -> str:
    """One sentence situating `chunk` within `full_document`, for better graph extraction."""
    response = await llm_client.messages.create(
        model="claude-haiku-4-5-20251001",  # a cheap/fast model is fine for this — it's a bounded task
        max_tokens=150,
        system=[{
            "type": "text",
            "text": f"<document>\n{full_document}\n</document>",
            "cache_control": {"type": "ephemeral"},  # cache the full doc — see below
        }],
        messages=[{
            "role": "user",
            "content": f"Here is the chunk to situate:\n<chunk>\n{chunk}\n</chunk>\n\n"
                       "Give a short, succinct context sentence situating this chunk within "
                       "the document, for the purpose of improving retrieval. If the document "
                       "has a date, include it. Answer with only the context sentence.",
        }],
    )
    context = response.content[0].text
    return f"{context}\n\n{chunk}"  # prepend, then this becomes the episode_body

blurbed = await generate_chunk_context(chunk, full_document, llm_client)
await graphiti.add_episode(
    name=f"{doc_id}_chunk_{i}",
    episode_body=blurbed,
    source=EpisodeType.text,
    source_description=f"{region} {lifecycle_stage} specification",
    reference_time=document_date,
)
```

**Use prompt caching for this step, not as an optimization but as the default.** You're sending the same full document as context for every chunk from that document — cache it as the prompt prefix (as above) and only the target chunk changes per call. Providers commonly discount cached-prefix tokens by ~90%; skipping this on a multi-chunk document means paying full price to re-send the same document dozens of times.

## Provenance and metadata tagging

This is more consequential to whether the finished graph is trustworthy than any graph-theory decision in the schema. Nothing in Graphiti enforces that you do this — get it right at the ingestion layer, because retrofitting provenance onto an already-ingested graph is much harder than tagging it going in. At minimum, carry forward on every unit:

- Source document ID and filename
- Origin/partition (region, tenant, business unit — whatever your `group_id` maps to)
- Lifecycle stage or version status, if your domain has one
- Section/page location within the source
- Ingestion timestamp (separate from `reference_time`, which is the *content's* date)

Map these onto the episode via `group_id` (for the partition — see `graphiti-knowledge-graph`) and onto your custom `Document` entity's properties (for lifecycle stage, source filename, etc. — see that skill's `entity-edge-types.md`). `source_description` is also worth using consistently (it's a plain string Graphiti stores against the episode) — e.g. `"UK GL specification, section 4.2"` rather than a generic `"document"`.

## JSON episodes for structured data

```python
import json
product_data = {"id": "PROD001", "name": "Men's SuperLight Wool Runners", "price": 125.00}
await graphiti.add_episode(
    name="Product Update - PROD001",
    episode_body=json.dumps(product_data),   # must be a string, not a dict
    source=EpisodeType.json,
    source_description="Product catalog update",
    reference_time=datetime.now(),
)
```
JSON can be arbitrarily nested, but keep individual documents compact — they still have to fit in your LLM's context window at extraction time. For a large structured export, don't hand it over as one giant JSON episode; split it into per-record episodes (one per product, one per row) the same way you'd chunk prose.

## Bulk loading

```python
from graphiti_core.utils.bulk_utils import RawEpisode

bulk_episodes = [
    RawEpisode(name=f"chunk_{i}", content=blurbed_chunk, source=EpisodeType.text,
               source_description="...", reference_time=doc_date)
    for i, blurbed_chunk in enumerate(all_blurbed_chunks)
]
await graphiti.add_episode_bulk(bulk_episodes)
```

`add_episode_bulk` is faster for large batches but has a real limitation: **the bulk pipeline does not perform edge invalidation.** Use it for populating an empty graph or for data where you don't need temporal supersession to trigger — not for incrementally adding documents that are meant to update or correct facts already in the graph. For GL/AGL-style incremental ingestion where a later document should supersede an earlier fact, use `add_episode` (one at a time, or concurrently via your own task queue respecting `SEMAPHORE_LIMIT`), not the bulk path.

## Common mistakes

- **Feeding raw parser output directly as episode_body.** Skipping the contextual-blurb step is the single most common cause of "Graphiti's extraction quality is worse than I expected" — it's not a Graphiti problem, it's an input-quality problem.
- **Chunking by character count instead of document structure.** Splits tables mid-row and sentences mid-clause, destroying exactly the context extraction needs.
- **Setting `reference_time` to the ingestion timestamp instead of the document's actual date.** Silently breaks temporal correctness for anything that depends on point-in-time queries or supersession ordering.
- **Using `add_episode_bulk` for data that needs edge invalidation.** Bulk skips it entirely — facts that should supersede earlier ones won't.
- **Not caching the document prefix during blurb generation.** Repeatedly paying full price to re-send the same document context per chunk.
- **One giant JSON episode for a whole structured export.** Split per-record, the same way you'd chunk prose.

## Reference files

- `references/chunking-and-contextual-retrieval.md` — chunk sizing, segmentation algorithm detail, alternative chunking libraries, full contextual-retrieval cost/quality tradeoffs
- `references/episode-construction.md` — complete episode-type reference, `RawEpisode`, message-format specifics, structured-data nesting guidance
- `references/ingestion-pipeline-recipe.md` — an end-to-end pipeline recipe (parse → segment → blurb → tag → ingest) with a phased rollout approach for a multi-source, multi-partition corpus
