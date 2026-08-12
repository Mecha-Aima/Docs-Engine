# Knowledge Engine for Multi-Region Enterprise Documentation
## Context Document and Implementation Plan

---

## 1. The Problem

A multinational company operates in multiple regions (for example: Malaysia, Australia, the UK, India). Each region produces its own documentation, and that documentation falls into two recurring lifecycle categories:

- **GL (Go Live)** — documentation describing a feature or process at or before launch
- **AGL (After Go Live)** — documentation produced after launch, which may update, correct, extend, or supersede GL content

Documents arrive in every common enterprise format: PDFs, Word files (often with embedded tables and images), spreadsheets, and Markdown. Because regions operate semi-independently, the same feature or process can be documented differently, incompletely, or not at all in different regions — even though the underlying facts are connected. A feature might be fully documented in one region while only mentioned in passing, or not mentioned at all, in another.

The practical failure mode: a support agent or client in one region asks whether a feature exists (for example, "can the product detect an obstacle approaching from the side?"), and the honest answer is scattered across a different region's paperwork entirely. Nobody has time to manually cross-reference hundreds of documents across four or more regions, so the answer ends up wrong, slow, or "we don't know" — even though the knowledge exists somewhere in the company.

This is a **knowledge fragmentation problem**, not a document-search problem. The information isn't missing; it's disconnected. Two standard approaches fall short here:

- **Vector-chunk RAG** retrieves text similar to a query, but has no persistent model of entities, no way to track how a fact changes between a GL and an AGL document, and no way to say "this fact came from a specific region's document, dated X."
- **A traditional knowledge graph** improves on this by explicitly modeling entities and relationships, enabling multi-hop reasoning — but only if its schema (node types, edge types) is predefined up front, which breaks the moment the corpus contains an entity type or relationship nobody anticipated when the schema was designed.

Because the relationships that matter here are causal ("why did this feature move from GL to AGL, and what depends on it") and cross-context ("how does a passing mention in one region's documents connect to a full implementation described in another"), the knowledge representation layer has to take priority over the retrieval mechanism. The graph is the product; search is a way of querying it.

**Important scoping note:** although GL/AGL, multi-region automotive documentation is the concrete first application, this system is being built as a **generic knowledge engine** — the ingestion pipeline, graph engine, and retrieval layer should not hard-code assumptions that only make sense for this one domain. The domain-specific pieces (what an "entity" or "relationship" means, what counts as GL vs. AGL) are configuration, not core architecture, so the same engine can later ingest a different kind of enterprise document corpus without a rebuild.

---

## 2. What We're Building

A living, self-improving knowledge engine that:

- Ingests documents in any common enterprise format without flattening their structure (tables, images, layout, and reading order preserved)
- Builds and continuously evolves a graph that captures entities, relationships, properties, and cross-region/cross-lifecycle connections — without requiring a fully predefined schema
- Tags every piece of knowledge with metadata (region, GL/AGL status, source document, timestamp, confidence) so provenance is never lost
- Tracks how facts change over time, so a later document can update or supersede an earlier one without deleting history
- Lets an agent answer cross-region questions ("does this feature exist anywhere in the company, and where?") by traversing the graph rather than guessing from text similarity
- Keeps retrieval fast and bounded, even as the corpus grows into the thousands of documents
- Exposes all of this through an MCP (Model Context Protocol) server, so any compatible AI agent can query the same knowledge base without custom integration work

The architecture has three stages:

1. **Ingestion** — turn heterogeneous documents into a structured, metadata-tagged form the graph engine can consume
2. **Knowledge graph (mapping)** — map that structured content to entities and relationships, and merge it into a continuously evolving graph
3. **Retrieval** — answer queries using a combination of lexical (BM25) search and semantic (embedding) search, both operating against the graph

---

## 3. The Core Build Decision: Adopt Graphiti as the Graph Engine

Building a schema-flexible, temporally-aware, provenance-tracking graph engine from scratch is a multi-year infrastructure project on its own — it is not something to attempt as a component of a larger applied project. Fortunately, an open-source library already implements almost exactly this: **Graphiti**, built by Zep.

### 3.1 What Graphiti is

Graphiti is a Python library (`pip install graphiti-core`), not a hosted product. It is Apache 2.0 licensed — a permissive license with no copyleft obligations, meaning it can be used inside a closed or eventually commercial system without any requirement to open-source that system. It runs against a graph database hosted independently (Neo4j, FalkorDB, Kuzu, or Amazon Neptune are all supported) and calls an LLM provider of choice for extraction (OpenAI by default, but Anthropic, Gemini, Groq, and Azure OpenAI are all supported directly).

### 3.2 What Graphiti provides out of the box

- **Open entity/relationship extraction** — an LLM call pulls entities and relationships out of a piece of text without requiring a fixed list of types decided in advance, while still allowing custom types to be defined and enforced where structure is wanted (see Section 5).
- **Temporal fact management** — every relationship (edge) carries a validity window. When new information contradicts an existing fact, Graphiti closes the old edge's validity interval instead of deleting it. Both "what's true now" and "what was true at any point in time" remain queryable. This is the mechanism that naturally represents an AGL document updating or overriding a GL fact.
- **Episodic ingestion with provenance** — each unit of ingested content ("episode") is tracked individually, and every entity and fact traces back to the episode(s) that produced it. Attaching region, document ID, and lifecycle stage as metadata on an episode gives full provenance for free.
- **Namespacing (`group_id`)** — data can be partitioned into named groups, with the ability to query within one group or across several. This maps cleanly onto "region" as a first-class partition, and cross-region queries ("is this documented anywhere else?") become cross-group_id queries.
- **Hybrid search built in** — BM25 keyword search, semantic (embedding) search, and graph traversal are combined and fused automatically, with the ability to bound and re-rank results by distance from a specific starting node. This is exactly the "lexical search plus semantic search" retrieval layer required — it does not need to be built separately.
- **An existing MCP server** — a ready-to-run MCP server ships in the Graphiti repository, exposing search, entity lookup, and episode management as MCP tools.

### 3.3 What Graphiti does not give you — the part that has to be built

Graphiti's design center is *episodic* data: conversational turns, events, structured logs — short, self-contained pieces of information arriving in a stream. That focus has a direct consequence: **Graphiti is not a document parser, and feeding it raw dumped PDF text produces noticeably worse graphs than feeding it well-prepared chunks.** In practice this means:

- There is a practical size limit on how much text can go into a single episode; long documents must be **chunked before ingestion**, not handed over whole.
- Naive chunking (splitting by character count) tends to produce chunks that are missing surrounding context, which measurably hurts the LLM's ability to extract correct entities and relationships from them.
- The documented fix — used by Zep's own team on real projects — is to generate a short, LLM-written "contextual blurb" for each chunk (a sentence or two situating it within the source document) and prepend that blurb before the chunk is added as an episode. This is a cheap, well-validated technique (Anthropic calls it "contextual retrieval") and should be treated as a required ingestion step, not an optional enhancement.

So the honest scope of "using Graphiti" is: **the graph, temporal, retrieval, and MCP layers are reused wholesale; a purpose-built ingestion and chunking layer has to be written to bridge enterprise documents into the episode format Graphiti expects.** That bridge is glue code — a few hundred lines — not a reimplementation of anything Graphiti already does.

---

## 4. Component 1: Ingestion Pipeline

Responsible for turning a PDF, Word file, spreadsheet, or Markdown file into a set of metadata-tagged episodes ready for the graph.

**Document parsing — Docling.** Docling (open-source, from IBM Research) inspects a document, detects native text vs. scanned pages vs. tables vs. images, and produces one structured representation of the whole document with layout, reading order, and table structure preserved — rather than flattening everything to plain text. It handles PDF, Word, PowerPoint, HTML, and images natively, and includes a lightweight vision-language model backend for scanned/image-heavy pages when OCR alone isn't enough.

**Segmentation.** Split Docling's structured output into paragraph- or section-sized units using its own layout boundaries (headings, table boundaries, figure/caption pairs) rather than arbitrary character counts. Keep tables intact as single units where possible rather than splitting them.

**Contextual blurb generation.** For each unit, generate a one- to two-sentence blurb describing where it sits in the source document (e.g., "This table is from the [Region] GL specification, section 4.2, describing sensor thresholds") and prepend it to the unit before it becomes an episode. This step is what makes Graphiti's extraction reliable on document-shaped input (Section 3.3).

**Metadata tagging.** Every unit carries forward, at minimum:
- Source document ID and filename
- Region
- Lifecycle stage (GL or AGL)
- Section/page location
- Ingestion timestamp

This tagging step is more consequential to the project's success than any graph-theory decision here — it is what makes "where did this fact come from" answerable later, and nothing in Graphiti enforces that it's done correctly. Get this right first.

**Output.** Each tagged, blurb-prefixed unit is submitted to Graphiti via `add_episode()`, with the metadata attached as episode properties and the region encoded as the episode's `group_id`.

---

## 5. Component 2: The Knowledge Graph (Mapping Layer)

This is where ingested content becomes structured entities and relationships, using Graphiti as described in Section 3.

### 5.1 Entity and edge schema — broad enough to fit any enterprise, not just one vertical

Because this is being built as a **generic knowledge engine**, the schema is deliberately kept vertical-agnostic: the entity and edge types below are structural concepts every enterprise has (products, processes, policies, organizational units, documents, dated events), not concepts specific to automotive or any other single domain. GL/AGL-style lifecycle tracking, region, and domain-specific nuance are handled as **properties on these generic types**, not as additional node types — this is what keeps the schema from having to be redesigned every time it meets a new kind of business. Graphiti supports enforcing these defined types while still letting genuinely new ones emerge from open extraction and get reviewed before being added to the working vocabulary (Section 5.2).

Proposed starting entity types:

| Entity type | Represents | Example in a product/manufacturing company | Example in an enterprise software/fintech company |
|---|---|---|---|
| `Organization` | Any company, subsidiary, business unit, or department | A regional manufacturing division | A regional office (e.g., US, UK, Pakistan, China) |
| `Product` | A product, platform, or system the company builds or sells | A vehicle model | A software platform |
| `Capability` | A functional capability or feature of a product | Obstacle detection | Automated lease/loan calculation |
| `Process` | A business process, workflow, or procedure | A manufacturing or QA process | A loan origination workflow |
| `Requirement` | A stated rule, specification, or constraint | A safety specification | A regulatory requirement (e.g., IFRS 16 compliance) |
| `Policy` | An internal policy or external standard/regulation governing something | An internal safety standard | A local financial regulation |
| `Document` | The source document itself, as a first-class node | A GL/AGL specification PDF | Release notes, a contract, an SOP |
| `Event` | A dated occurrence with a lifecycle stage | A go-live date | A software release, a client onboarding milestone |

Proposed starting edge types:

| Edge type | Represents |
|---|---|
| `PART_OF` | Structural containment — a module is part of a product, a team is part of an organization |
| `IMPLEMENTS` | A product or component implements a capability |
| `DEPENDS_ON` | One capability, process, or requirement depends on another |
| `GOVERNED_BY` | A capability or process is governed by a policy or requirement |
| `OWNED_BY` | An organizational unit or role is responsible for a product, process, or document |
| `SUPERSEDES` | One document, fact, or version replaces an earlier one — this carries the GL→AGL relationship generically, without GL/AGL being a node type |
| `MENTIONED_IN` | Any entity is referenced in a document, possibly only in passing |
| `RELATED_TO` | A deliberate catch-all for relationships the extraction step surfaces that don't cleanly fit the types above — one honest "unclassified but real" edge is preferable to force-fitting everything into a type it doesn't belong in |

**How domain-specific and lifecycle detail gets captured without expanding the schema:**

- **Optional, Extensible Source Context (`source_context`)**: Lifecycle classification (GL/AGL or equivalent) is optional and source-scoped via `source_context: dict[str, str]` (or legacy `lifecycle_stage`), stored on episode/fact provenance rather than on canonical entity nodes. Generic documents, specs, policies, or research papers without GL/AGL states can be ingested with `lifecycle_stage=None`.
- **Entity Identity Scoping**: Canonical entities (`Product`, `Capability`, `Organization`) maintain stable semantic identity and do not become inherently GL/AGL merely because a source document carries that context.
- **Temporal Validity vs. Lifecycle**: Graphiti's temporal validity (`valid_at`/`invalid_at`) measures when a fact is active/valid in time, which is strictly distinct from domain/business lifecycle classification labels.
- **Region** stays represented purely as a Graphiti `group_id` (Section 5.3), never as a node type, so expanding into a new market never requires a redesign.
- **Domain-specific sub-classification** — e.g., distinguishing a safety-related capability from a financial-calculation capability — is handled with a `subtype` string property on `Capability` and `Product` (for example `subtype: "safety_feature"` vs. `subtype: "financial_module"`), rather than creating a new node type per domain. This lets the extraction step surface real domain nuance while the core schema stays fixed across every vertical the engine is ever pointed at.

These eight entity types and eight edge types are intentionally minimal. The point is to guarantee that the concepts virtually any enterprise document corpus needs (products, processes, ownership, governance, supersession, provenance) are always modeled consistently, while leaving room for extraction to surface genuinely new entity types — a part number scheme, a certification standard, a named test procedure, a specific financial instrument — without forcing them into an ill-fitting category.

### 5.2 Schema governance

New entity or edge types proposed by open extraction (i.e., anything the LLM surfaces that isn't in the table above) should be logged and reviewed by a person before being promoted into the enforced vocabulary, at least for the first few hundred documents. This is a deliberate choice to prioritize graph correctness over full automation early on — a bad automatic merge (treating two different features as the same one, or accepting a nonsensical relationship type) is far more damaging to trust in the system than a slower rollout. Automatic governance can be revisited once there's a track record of what kinds of new types tend to appear.

### 5.3 Region as a graph dimension

Represent each region as a Graphiti `group_id`. This gives region-scoped queries ("what does Region A's documentation say about this feature") and cross-region queries ("does this feature appear in any other region's `group_id`") without extra infrastructure — both are native query patterns Graphiti already supports.

### 5.4 The GL/AGL conflict rule

Graphiti's temporal mechanism will automatically treat a later fact as invalidating an earlier one when they're recognized as being about the same thing. But *what to do when a GL and an AGL fact genuinely conflict*, rather than one simply updating the other, is a policy decision no general-purpose graph engine can make on its own. Recommended default: **an AGL fact supersedes a conflicting GL fact by default, but the superseded GL fact is marked `disputed` rather than silently closed**, and both remain visible with their source document when directly queried. This should be treated as a starting policy to validate against real conflicting documents, not a permanent rule.

### 5.5 Cross-region entity resolution

The hardest problem in this project is not graph mechanics — it's recognizing that two different phrasings from two different regions describe the same underlying feature (for example, "collision avoidance module" vs. "proximity-based intersection sensor"). Graphiti's default entity resolution uses semantic similarity of names and summaries, which will catch some of this automatically but not all of it. Plan for:

- A manually curated alias/synonym list, seeded from known naming differences across regions' documentation conventions, checked before falling back to automatic semantic matching
- Periodic human review of low-confidence automatic entity merges — a false merge (two distinct features treated as one) is worse for a support-facing tool than a missed merge, so bias the system toward under-merging until there's confidence in the resolution quality

---

## 6. Component 3: Retrieval

Retrieval is not a separate system to build — it is Graphiti's built-in hybrid search, configured and tuned for this use case.

- **Lexical search (BM25/full-text)** — matches exact terms: proper nouns, feature codes, part numbers, region names. This is the fast, precise first pass and is essential here because LLM-based semantic matching is measurably weaker on alphanumeric codes and IDs than on natural language — exactly the kind of token that fills enterprise technical documentation.
- **Semantic (embedding) search** — catches paraphrased queries where the literal wording doesn't match anything in the documents (the "sensors to detect incoming cars" vs. "proximity-based collision avoidance module" case).
- **Graph-bounded traversal** — search results can be re-ranked or expanded by proximity to a specific starting node, keeping retrieval fast and predictable rather than requiring an open-ended graph search that could take hundreds of hops on a large corpus.
- **Fusion** — Graphiti combines lexical, semantic, and graph-topology signals into one ranked result set automatically.

The main tuning work here is empirical, not architectural: build a small hand-written set of test questions (including cross-region ones, like the obstacle-detection example in Section 1) and check that the fused ranking actually surfaces the right facts before considering retrieval "done."

---

## 7. Component 4: Exposure Layer (MCP Server)

Extend Graphiti's existing MCP server rather than building a new one from scratch. On top of its built-in search and entity-lookup tools, add one domain-specific tool:

`check_feature_exists(feature_description, region=None)` — runs the hybrid search; if nothing is found within the requesting region's `group_id`, automatically re-queries across all other regions and reports "not found in your region, but documented in Region X" rather than requiring the calling agent to chain several generic tool calls correctly every time. This single tool is the direct answer to the failure mode described in Section 1, and it deserves to be purpose-built rather than left to the calling agent's judgment.

---

## 8. Cost-Effective Architecture — Concrete Recommendations

This is being built by students, but the eventual users are enterprise-scale. The following choices are aimed at keeping the running cost near zero during development and demo, while staying on components that scale to a paid tier without a rebuild if the project needs to grow later.

### 8.1 Graph database: self-hosted, not managed cloud

| Option | Cost | Notes |
|---|---|---|
| **Neo4j Community Edition, self-hosted (Docker)** | Free, no node/relationship limits | GPLv3 license — free for internal use; single-node only (no clustering), which is not a limitation at project scale |
| Neo4j AuraDB Free (managed) | Free, but capped | Public sources disagree on the exact cap (reported as either roughly 50K nodes/175K relationships or 200K/400K) — confirm the current limit in the console before relying on it, and note it has no backups |
| **FalkorDB, self-hosted (Docker)** | Free for self-hosted use (Server Side Public License) | Built specifically for GraphRAG-style workloads: native vector indexing out of the box (removing a separate step to set up vector search), and independent benchmarks show meaningfully lower query latency than Neo4j at the traversal patterns this project needs; supports the Bolt protocol so it's a low-effort swap if Neo4j is set up first |

**Recommendation:** self-host rather than use a managed free tier — it removes the node-count ceiling entirely, which matters once ingestion moves past a small pilot batch. Between the two self-hosted options, FalkorDB is worth prototyping first specifically because its native vector index removes a setup step and its lower latency benefits the bounded-traversal retrieval pattern this project relies on; Neo4j remains the safer fallback given its far larger ecosystem, documentation, and community support if something about FalkorDB proves awkward. Either runs as a single Docker container.

### 8.2 LLM for extraction and contextual blurbs: the actual cost driver

Every episode added to Graphiti triggers at least one LLM call for entity/relationship extraction, and every chunk needs one call for its contextual blurb. This is the line item that scales with corpus size, so model choice here matters more than the graph database choice.

As of mid-2026, per-million-token API pricing among viable options looks roughly like this (input/output per million tokens):

| Model tier | Approx. price | Notes |
|---|---|---|
| DeepSeek V4-Flash | ~$0.14 / $0.28 | Cheapest broadly-available capable model; drops further with prompt caching |
| Gemini Flash-Lite tier | ~$0.10–0.30 / $0.40–1.50 | Google also offers a genuinely free tier suitable for prototyping (rate-limited, not for production volume) |
| GPT-5 mini/nano tier | ~$0.05–0.25 / $0.40–2.00 | OpenAI's Batch API gives a further 50% discount on top of these rates |
| Claude Haiku tier | ~$1 / $5 | More expensive than the above but strong instruction-following, useful if extraction quality on a cheaper model proves unreliable |

**Recommendations, in order of impact:**

1. **Use a budget-tier model (DeepSeek V4-Flash, Gemini Flash-Lite, or a GPT-5 mini/nano tier) for extraction and blurb generation**, not a flagship model. Entity/relationship extraction from a well-prepared chunk is a bounded, structured task — it does not need frontier reasoning quality, and cost differences between tiers here are commonly 10–50x for a task where quality differences are much smaller.
2. **Use batch processing for ingestion.** Ingestion is not a real-time operation — new documents arrive and get processed as a background job, not while a user is waiting. Every major provider offers roughly a 50% discount for batch (asynchronous) API calls. This should be the default mode for the ingestion pipeline, not an optimization added later.
3. **Use prompt caching for the contextual blurb step.** Generating a blurb for many chunks from the same source document repeatedly sends that document (or a large excerpt of it) as context. Providers cache repeated prompt prefixes at a fraction of the normal input cost (commonly 90% cheaper on the cached portion) — structure the blurb-generation prompt so the full document goes in a cached prefix and only the target chunk changes per call.
4. **Test smaller/cheaper models for extraction quality before committing.** Budget-tier and self-hosted small models show a measurably higher rate of malformed structured output and repetition failures than mid-tier models — this is a documented failure mode, not a hypothetical one. Run the same 15–20 real document chunks through two or three candidate models during the initial spike (Section 9, Phase 0) and compare extraction quality directly, rather than assuming the cheapest option is automatically good enough.
5. **Keep a free-tier development loop separate from a paid production budget.** Several providers' free tiers (Gemini's free tier, or free rate-limited access to open models via aggregators such as OpenRouter) are genuinely usable for day-to-day development and testing — just don't plan the eventual production cost estimate around free-tier numbers, since those tiers are explicitly not meant for sustained volume.

### 8.3 Embeddings

Embedding cost is a minor line item regardless of provider — small embedding models typically run at a fraction of a cent per million tokens, and Graphiti's semantic search only needs embeddings computed once per entity/fact, not per query. This is not worth optimizing before extraction cost is under control; use whatever embedding provider is already configured for the LLM being used for extraction, to avoid managing a second provider account.

### 8.4 Document parsing cost

Docling runs locally — there is no per-page or per-document API cost for parsing itself. The only cost in the ingestion pipeline is the LLM calls for contextual blurbs and extraction (Section 8.2), not the parsing step.

### 8.5 A rough cost model to budget against

Before ingesting a full corpus, estimate: (number of documents) × (average chunks per document) × (cost per extraction call + cost per blurb call, at the chosen budget-tier pricing, with batch and caching discounts applied). Running this arithmetic against even a rough corpus-size estimate before ingesting everything at once avoids an unpleasant surprise partway through a batch job — this is a five-minute spreadsheet, and worth doing before Phase 2 (Section 9) begins in earnest.

---

## 9. Phased Build Plan

**Phase 0 — Validation spike (1–2 weeks).** Stand up FalkorDB or Neo4j Community Edition plus Graphiti locally via Docker. Manually feed it 15–20 real document chunks as episodes, with region and GL/AGL metadata attached, using a budget-tier LLM. Confirm: custom entity/edge types behave as expected, `group_id` querying works as documented, and a hand-crafted GL→AGL contradiction correctly triggers temporal supersession. This validates the entire "build on Graphiti" approach before investing in the full ingestion pipeline — if something about extraction quality or graph behavior doesn't hold up on real data, it's far better to find out here.

**Phase 1 — Ingestion MVP.** Build the Docling-based pipeline for PDF and Word (the two most common formats) end to end: parsing → segmentation → contextual blurb generation → metadata tagging → episode ingestion. Scope to one region, GL documents only, to start. This alone is a demonstrable deliverable: structure-preserving, provenance-tagged ingestion into a working graph.

**Phase 2 — Multi-region, GL/AGL lifecycle.** Add a second region and AGL documents. This is where temporal supersession and the conflict-resolution policy (Section 5.4) get exercised for real, and where most of the actual domain-modeling problems will surface — particularly cross-region entity resolution (Section 5.5).

**Phase 3 — Retrieval tuning and MCP exposure.** Build and wire up the `check_feature_exists` tool (Section 7), tune the lexical/semantic balance against a hand-built test question set (including a cross-region question matching the scenario in Section 1), and expose the finished system via MCP to a demo agent client.

**Explicitly deferred beyond v1:**
- Full decision-trace/audit modeling (who approved a change, and why) — a real capability gap beyond fact provenance, and not required to answer "does this feature exist and where"
- A fully automatic, zero-review schema-evolution pipeline — keep the human review step (Section 5.2) until the graph has enough history to trust automatic governance
- A standalone vector database — both supported graph backends provide native vector indexing, so this is not needed at any phase

---

## 10. Known Risks

- **Extraction cost scales with chunk count, not document count.** Smaller chunks produce richer, more accurate graphs (this is Graphiti's own documented guidance), which directly trades off against the cost-per-chunk math in Section 8.2 — this tension needs to be tuned empirically, not assumed away.
- **Budget-tier and local models are less reliable at structured extraction** than mid-tier or frontier models — expect a higher rate of malformed output, and validate this directly (Section 8.2, point 4) rather than discovering it after a large ingestion run.
- **LLMs are weak on IDs, part numbers, and codes** — common throughout enterprise technical documentation. This is exactly what BM25/lexical search exists to catch, and is a reason not to rely on semantic search alone even where it's available.
- **A bigger graph is not automatically a better-answering graph.** Retrieval and ranking quality need to be tested independently of extraction completeness — a thorough graph with poorly tuned retrieval will still answer badly.

---

## 11. Sources Consulted

- Docling — datacamp.com/tutorial/docling, llamaindex.ai/glossary/what-is-docling, arxiv.org/pdf/2509.11720
- Graphiti / Zep — github.com/getzep/graphiti, help.getzep.com/graphiti, help.getzep.com/chunking-large-documents, blog.getzep.com/building-a-russian-election-interference-knowledge-graph, pypi.org/project/graphiti-core
- Graphiti licensing — github.com/getzep/graphiti/blob/main/LICENSE, github.com/getzep/graphiti/blob/main/pyproject.toml, blog.getzep.com/announcing-a-new-direction-for-zeps-open-source-strategy
- Neo4j pricing/limits — neo4j.com/cloud/platform/aura-graph-database/faq, checkthat.ai/brands/neo4j/pricing, saastweaks.com/startup-credits/neo4j-auradb-free-plan
- FalkorDB vs. Neo4j — knodegraph.com/blog/falkordb-vs-neo4j, checkthat.ai/brands/neo4j/alternatives, puppygraph.com/blog/falkordb-vs-neo4j
- LLM API pricing (2026) — cloudzero.com/blog/llm-api-pricing-comparison, spheron.network/blog/llm-api-pricing-comparison-gpt-claude-gemini-deepseek-2026, pecollective.com/blog/llm-api-pricing-comparison, benchlm.ai/llm-pricing
- GraphRAG cost/reliability limitations — arxiv.org/html/2507.03226v2, arxiv.org/html/2605.20815v1
