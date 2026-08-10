# End-to-End Ingestion Pipeline Recipe

A recipe for turning a folder of heterogeneous enterprise documents (PDFs, Word files with embedded tables/images, spreadsheets, Markdown) into a Graphiti-backed graph, generalized from a multi-region/multi-lifecycle documentation use case but applicable to any corpus where you need structure-preserving, provenance-tagged ingestion.

## Pipeline stages

```
[Raw files] → Parse → Segment → Blurb → Tag → add_episode() → [Graph]
```

**1. Parse.** Use a structure-aware parser rather than a naive "extract all text" tool — you need reading order, table structure, and layout preserved so the segmentation step has real boundaries to work with. Docling (open-source, IBM Research) handles PDF, Word, PowerPoint, HTML, and images natively, distinguishes native text from scanned pages, and includes a lightweight VLM backend for scanned/image-heavy pages where OCR alone falls short. Whatever parser you choose, the output you want is: text with headings/sections identified, tables kept as structured units (not flattened to prose), and reading order preserved.

**2. Segment.** Split the parsed output into paragraph/section-sized units along the parser's own structural boundaries (see `chunking-and-contextual-retrieval.md` for the algorithm). This is the step most naive pipelines skip or do wrong — it's worth more engineering attention than the extraction step itself, because a badly segmented input caps how good extraction can possibly be regardless of model quality.

**3. Blurb.** For each segment, generate a one-to-two-sentence contextual blurb (see `chunking-and-contextual-retrieval.md`) and prepend it. Use prompt caching keyed on the source document so blurb generation cost doesn't scale linearly with chunk count.

**4. Tag.** Attach metadata that survives into the episode/entity properties: source document ID and filename, partition (region/tenant → `group_id`), lifecycle stage or version status, section/page location, ingestion timestamp. This is the step that makes "where did this fact come from" answerable later — see the main SKILL.md for the minimum field set.

**5. Ingest.** Submit via `add_episode()`, with metadata attached as episode properties/`source_description` and the partition encoded as `group_id`. Use custom `entity_types`/`edge_types`/`edge_type_map` if you've defined them (see `graphiti-knowledge-graph`).

```python
async def ingest_document(graphiti, parsed_doc, region: str, lifecycle_stage: str,
                            entity_types: dict, edge_types: dict, edge_type_map: dict):
    segments = segment_by_structure(parsed_doc)  # your structure-aware segmentation
    for i, segment in enumerate(segments):
        blurbed = await generate_chunk_context(segment.text, parsed_doc.full_text, llm_client, model="claude-haiku-4-5-20251001")
        await graphiti.add_episode(
            name=f"{parsed_doc.id}_seg_{i}",
            episode_body=f"{blurbed}\n\n{segment.text}",
            source=EpisodeType.text,
            source_description=f"{region} {lifecycle_stage} — {parsed_doc.filename}, {segment.location}",
            reference_time=parsed_doc.effective_date,
            group_id=f"region_{region}",
            entity_types=entity_types,
            edge_types=edge_types,
            edge_type_map=edge_type_map,
        )
```

## Concurrency and throughput

Each `add_episode` call triggers multiple LLM calls (extraction, deduplication, summarization). Respect `SEMAPHORE_LIMIT` (see `graphiti-knowledge-graph/references/providers.md`) rather than firing every document's segments as unbounded concurrent tasks — an `asyncio.Semaphore` wrapping your ingestion loop, sized to match, is enough:

```python
sem = asyncio.Semaphore(int(os.environ.get("SEMAPHORE_LIMIT", 10)))
async def bounded_ingest(coro):
    async with sem:
        return await coro
await asyncio.gather(*(bounded_ingest(ingest_document(...)) for doc in documents))
```

## A rough cost model before you ingest everything at once

Before running a full corpus through the pipeline, estimate: `(number of documents) × (average segments per document) × (cost per blurb call + cost per extraction call, at your chosen model's pricing, with batch/caching discounts applied)`. This is a five-minute spreadsheet, and it's worth doing before a large ingestion run — not after discovering the actual cost partway through one. Two variables move this estimate more than anything else:

- **Model tier for extraction and blurbs.** These are bounded, structured tasks — a budget-tier model is usually sufficient, and the cost difference between budget and flagship tiers for this kind of task is commonly 10–50x for a comparatively small quality gap. Validate this on your own data (see the checkpoint below) rather than assuming it.
- **Chunk/segment count.** Smaller segments produce richer graphs but proportionally more LLM calls — this is a real tradeoff to tune empirically, not something to resolve by picking whichever number feels safest.

## Validate before scaling up (a cheap spike, not a formality)

Before building the full pipeline, manually run 15–20 real segments through it with your chosen budget-tier model and confirm:

- Custom entity/edge types extract as expected (if you're using prescribed types)
- `group_id` partitioning behaves as expected for a cross-partition query
- A hand-crafted contradiction (the same fact stated two ways, as if a later document updated it) correctly triggers temporal supersession — not just "some edge changed," but the specific behavior you're relying on

This validates the entire "build ingestion on top of Graphiti" approach on real data before you've invested in the full pipeline. If extraction quality or graph behavior doesn't hold up here, it's far cheaper to find out now than after ingesting a full corpus.

## A sane rollout order for a large, multi-partition corpus

1. **One source type, one partition, ingestion-only.** Get parse → segment → blurb → tag → ingest working end to end for the most common document format and a single region/tenant. This alone is a demonstrable, structure-preserving, provenance-tagged pipeline.
2. **Add a second partition and the temporal-conflict case.** This is where supersession and your conflict-resolution policy (see `graphiti-knowledge-graph/references/temporal-model.md`) get exercised for real, and where cross-partition entity-resolution problems actually surface — they're much harder to predict in the abstract than to observe in real data.
3. **Retrieval tuning and exposure.** Only after the graph itself is trustworthy does it make sense to invest heavily in search tuning and MCP exposure (see `graphiti-retrieval`) — tuning retrieval against a graph whose extraction quality is still shaky wastes the tuning effort.

Deliberately defer anything that isn't required to answer your core query pattern: full decision-trace/audit modeling, a fully automatic zero-review schema-evolution pipeline, or a standalone vector database (both Neo4j and FalkorDB provide native vector indexing — a separate vector store is not needed at any phase of a Graphiti-based system).
