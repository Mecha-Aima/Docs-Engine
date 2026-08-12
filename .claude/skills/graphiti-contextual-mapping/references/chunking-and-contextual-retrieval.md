# Chunking and Contextual Retrieval — Deep Dive

## Why chunk size matters specifically for graph extraction

This isn't the usual RAG-chunking tradeoff of "smaller chunks = more precise retrieval, bigger chunks = more context." For Graphiti, chunk size and quality directly determine how much of the entity/relationship structure in a passage the extraction LLM can actually recognize. A chunk that's too large forces the extraction call to compress many entities and relationships into one pass, increasing the chance of missed or merged entities. A chunk that's too small (or badly split) severs a fact from the context that makes it interpretable at all.

**Concrete starting point:** Zep's own cookbook (Zep is the managed platform built on Graphiti, and its team wrote the documented contextual-retrieval technique used here) recommends **500 characters or less per chunk, with roughly 50 characters of overlap** for optimal graph construction — small enough that Zep's underlying engine can capture granular entities and relationships. Treat this as a validated starting point to tune from, not a hard requirement — the right size depends on how dense your source documents are with distinct facts. A page of dense technical specifications may need smaller chunks than a page of narrative prose to keep each chunk's fact-density extraction-friendly.

**Don't optimize chunk size in isolation from cost.** Extraction cost scales with chunk count, not document count or page count — smaller chunks produce richer graphs but proportionally more LLM calls. This tension has to be tuned empirically against your actual budget, not assumed away in either direction (see the cost-modeling note in `ingestion-pipeline-recipe.md`).

## Segmentation algorithm

Prefer splitting at semantic/structural boundaries over fixed character counts:

1. **Primary split: paragraph boundaries.** Most natural units of a document already respect topic boundaries.
2. **Fallback: sentence boundaries**, only when a paragraph itself exceeds your target chunk size. Splitting mid-sentence should be a last resort, not a routine outcome.
3. **Structural elements as hard boundaries, never split across them:** headings, table boundaries, figure/caption pairs. A table split mid-row loses the row's meaning entirely — keep tables as atomic units even if that means a chunk larger than your usual target.

If you're using a structure-aware document parser (e.g. Docling), do this segmentation against its structured output — headings, section breaks, and table regions are already identified for you, so you're slicing along boundaries the parser already found rather than re-discovering them with heuristics over flat text.

**Alternative chunking libraries**, if you'd rather not hand-roll this: LangChain's text splitters, LlamaIndex's node parsers, Unstructured, or Chonkie. Each has structure-aware chunking options; the segmentation *principles* above apply regardless of which library does the splitting.

## The contextual-retrieval technique, in full

The problem naive chunking creates: a chunk in isolation often can't be correctly interpreted. "The threshold was raised to 15cm" means nothing to an extraction pass without knowing *what* threshold, in *which* system, from *which* document. Contextual retrieval solves this by asking an LLM to generate a short blurb that supplies exactly that missing context, and prepending it to the chunk before ingestion.

```python
async def generate_chunk_context(chunk: str, full_document: str, llm_client, model: str) -> str:
    response = await llm_client.messages.create(
        model=model,
        max_tokens=150,
        system=[{
            "type": "text",
            "text": f"<document>\n{full_document}\n</document>",
            "cache_control": {"type": "ephemeral"},
        }],
        messages=[{
            "role": "user",
            "content": (
                f"Here is the chunk we want to situate within the whole document:\n"
                f"<chunk>\n{chunk}\n</chunk>\n\n"
                "Please give a short succinct context to situate this chunk within the "
                "overall document for the purposes of improving search retrieval of the "
                "chunk. If the document has a publication date, please include the date "
                "in your context. Answer only with the succinct context and nothing else."
            ),
        }],
    )
    return response.content[0].text
```

Then: `episode_body = f"{context}\n\n{chunk}"`.

### Cost mechanics

- **Model choice:** this is a bounded, structured task (write one situating sentence) — a cheap/fast model is appropriate, not your flagship extraction model. Reserve model quality spend for the extraction step itself, where structured-output reliability actually matters more.
- **Prompt caching is not optional in practice.** Every chunk from the same document resends that document as context. Structure the call so the full document sits in a cached system-prompt prefix (`cache_control: {"type": "ephemeral"}` in the Anthropic API, or the equivalent mechanism for your provider) and only the per-chunk user message changes. Cached-prefix tokens are commonly discounted ~90% — for a 50-chunk document, this is the difference between paying for the document once vs. fifty times.
- **Batch processing** for the whole ingestion run (blurb generation + extraction) if your provider offers an async/batch API — ingestion is a background job, not a user-facing real-time call, so there's no reason not to take the ~50% batch discount most providers offer.

### What this buys you

Zep's own team validated this technique on real production graph-construction work (it's the same "contextual retrieval" technique documented by Anthropic for RAG generally, applied here to graph extraction specifically) — richer, more accurate entity/relationship extraction compared to naive chunking, at a small, cacheable cost per chunk. Treat skipping this step as the default explanation if extraction quality looks worse than expected on document-shaped input.
