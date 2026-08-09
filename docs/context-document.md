## Purpose of This Document

This is a **project context document**, not a final architecture specification. It captures the problem being solved, the reasoning behind candidate approaches, and the building blocks under consideration. Nothing here is locked in — components may be kept, swapped, or dropped as the project matures. The goal is to give anyone joining this project (or future-you) a single place to understand what is being solved and why certain classes of solutions are being proposed.

## The Problem

A multinational company (working example: an automotive manufacturer) operates in multiple regions — Malaysia, Australia, the UK, India, and others. Each region produces its own documentation, split into two lifecycle categories that recur across every region:

- **GL (Go Live)** — documentation describing a feature or process at/before launch
- **AGL (After Go Live)** — documentation produced after launch, which may update, correct, extend, or supersede GL content

Documents arrive in every common enterprise format: PDFs, Word files (often containing embedded tables and images), spreadsheets, and Markdown. Because regions operate semi-independently, the same feature or process may be documented differently, incompletely, or not at all in different regions — yet the underlying facts are connected. A feature might be fully implemented and documented in Australia while only mentioned in passing, or not mentioned at all, in Malaysia's documents.

The practical failure mode this causes: a support agent or client in Malaysia asks whether a feature exists (for example, "can the car detect other cars approaching at an intersection?"), and the honest answer is scattered across a different region's paperwork entirely. Nobody has time to manually cross-reference hundreds of documents across four or more regions, so the answer is either wrong, slow, or "we don't know" — even though the knowledge exists somewhere in the company.[^1][^2]

This is fundamentally a **knowledge fragmentation problem across regions and document lifecycles**, not a document-search problem. The information isn't missing; it's disconnected.

## Why Standard RAG and Even Plain Knowledge Graphs Are Insufficient

Vector-chunk RAG retrieves text similar to a query but has no persistent model of entities, no way to track how a fact changes between a GL and an AGL document, and no way to say "this fact came from an Australia document, dated X". A traditional knowledge graph improves on this by explicitly modeling entities and relationships, enabling multi-hop reasoning — but only if its schema (node types, edge types) is predefined, which breaks down the moment the corpus contains an entity type or relationship nobody anticipated when the schema was designed.[^3][^4][^5][^1]

Because causal relationships (why a feature moved from GL to AGL, what depends on what) and contextual relationships (how a Malaysia mention connects to an Australia implementation) are the actual point of this project — not just "finding similar text" — the knowledge representation layer has to take priority over the retrieval mechanism. This reframes the build: the **graph is the product**; search is a way of querying it.

## What We're Building

A living, self-improving knowledge engine that:

- Ingests documents of any common enterprise format without flattening their structure (tables, images, layout preserved)
- Builds and continuously evolves a **context graph** that captures entities, relationships, properties, causal links, and cross-region/cross-lifecycle connections — without requiring a predefined schema
- Tags every piece of knowledge with metadata (region, GL/AGL status, source document, timestamp, confidence) so provenance is never lost
- Lets an agent answer cross-region questions ("does this feature exist anywhere in the company, and where?") by traversing the graph rather than guessing from text similarity
- Keeps retrieval fast and bounded, even as the corpus grows into the thousands of documents
- Exposes all of this through an MCP server, so any AI agent (support bots, internal tools, LangGraph agents) can plug into the same living knowledge base without custom integration[^6][^7]

## Component 1: Document Ingestion (Any Format, Structure-Preserving)

Ingestion is the entry point and determines how much signal survives into the graph. The proposed approach treats a document not as flat text but as a set of typed regions:

- **Inspect** each document to detect native text, scanned content, embedded tables, and images/diagrams before choosing how to process it.[^8]
- **Segment** pages/sections into typed regions (heading, paragraph, table, image, chart) with position and reading order preserved, rather than arbitrary character-count chunking.[^9][^8]
- **Route by content type**: native text goes to a text extractor, scanned pages go through OCR or a vision-language model (VLM), tables go through table-structure extraction, images/diagrams get VLM-generated descriptions.[^10][^8]
- **Preserve cross-references as first-class data**: captions linked to figures, footnotes linked to claims, and any explicit references to other documents or sections should be captured as relationships to be added to the graph, not discarded during extraction.[^8]
- Applying an LLM-generated contextual blurb to each extracted unit before further processing (Anthropic's "Contextual Retrieval" approach) has been shown to reduce failed retrievals substantially and is a candidate low-cost addition at this stage.[^11][^12]

Every extracted unit carries its origin metadata forward — source document, region, GL/AGL tag, page/section location — so nothing downstream is ever disconnected from where it came from.

## Component 2: The Context Graph (Primary Component)

Given that causal and contextual relationships are the point of this project, the context graph is proposed as the central component, not an add-on to a vector index. Two distinct ideas feed into this component, and both should be considered as complementary layers rather than alternatives:

### 2a. Dynamic / Schema-Free Knowledge Structure

Rather than defining node types and edge types up front, the proposed pattern lets the schema emerge from the documents themselves and evolve as new documents arrive:

- **Extract**: an LLM performs open extraction — pulling out entities, relationships, and events without being constrained to a predefined list of types.[^4][^5]
- **Verify/Govern**: proposed new entities or relationship types are checked for consistency against what's already in the graph (does this contradict existing facts? Is it just a rename of something that already exists?) before being accepted.[^4]
- **Schema-evolve**: genuinely new node or edge types are added to the graph's working vocabulary rather than forced into an existing category.[^5][^13]
- **Merge**: the verified, schema-evolved knowledge is atomically merged into the existing graph, so ingestion of one new document never requires rebuilding the whole structure.[^4]

This directly satisfies the requirement that the system should discover new nodes, relationships, and properties as it ingests documents, rather than being limited to a fixed ontology decided before any documents were seen.

### 2b. Context Graph Layer (Provenance, Causality, and Decision Context)

A "context graph," as distinct from a plain knowledge graph, is proposed as an additional layer that carries information a bare entity/relationship graph doesn't naturally capture:[^14][^15][^16]

- **Provenance and grounding** on every node/edge: which document, which region, which extraction step produced this fact, and when.[^17][^14]
- **Temporal/causal structure**: not just "these two things are related" but "A happened before B" or "B superseded A" — the mechanism needed to represent a GL document being followed and partially overridden by an AGL document.[^18][^19]
- **Cross-region linkage as first-class relationships**: the same feature entity, referenced in multiple regional documents, should resolve to one canonical node with edges out to each regional source — this is the specific mechanism that lets an agent recognize "this is actually documented in Australia" when queried from Malaysia.[^20][^2]

Full "decision trace" context graphs (capturing who approved what, and why, as a business audit trail) go further than what's currently needed — that level of depth is worth keeping in mind as a future extension rather than a v1 requirement.[^16][^17]

### 2c. Metadata Tagging Standard (Proposed, Not Final)

Every node and edge in the graph is proposed to carry, at minimum: source document ID, region, lifecycle stage (GL/AGL), ingestion timestamp, and a confidence/extraction-method flag. This is what turns a generic graph into a system that can answer "where and when was this true" rather than just "is this true."

## Component 3: Vector Store — Complementary, Possibly Not Standalone

A dedicated, separate vector database is not strictly required, but embeddings in some form are likely necessary as a complement to the graph, not a replacement for it:

- Graph traversal needs an **entry point** — a way to map a natural-language query to the right starting node(s). Exact terms (IDs, proper nouns, region names) are handled well by lexical matching, but paraphrased queries ("sensors to detect incoming cars" vs. "proximity-based collision avoidance module") need semantic similarity to find the right node at all.[^21][^22]
- Many graph databases now support **native vector indexes** on nodes, which removes the operational need for a second standalone vector database (e.g., Pinecone/Qdrant) while still providing semantic matching where lexical search fails.[^23][^24]
- Proposed approach: treat embeddings as a property attached to graph nodes (used only as a fallback/second-tier search mechanism), rather than committing to a fully separate vector-store service. This keeps the system architecture simpler while still solving the exact-match limitation of lexical search.

## Component 4: Retrieval Strategy — Lexical-First, Bounded, Graph-Aware

The retrieval strategy discussed prioritizes speed and predictability over exhaustive search, addressing the concern that graph traversal could otherwise take hundreds of hops:

1. **Lexical pre-filter (grep/BM25-style)**: run the query's key terms against a full-text index over all extracted content and entity aliases first. This is near-instant and narrows a corpus of potentially millions of extracted units down to a small candidate set using exact terms, codes, and proper nouns.[^25][^26][^27]
2. **Entity linking / seeding**: matching lexical hits are resolved to specific nodes in the graph — these become the starting points ("seeds") for further exploration, rather than the graph being searched openly from scratch.[^28]
3. **Bounded graph traversal**: from each seed node, expand outward a strictly limited number of hops (e.g., one or two) to pull in directly connected entities, relationships, and their metadata — this is what keeps retrieval fast and predictable regardless of how large the graph grows.[^29][^30]
4. **Semantic fallback**: only if the lexical pass returns nothing (the query uses vocabulary that never literally appears in the documents) does the system fall back to embedding-based similarity search over node/entity descriptions.[^26][^21]
5. **Fusion/rerank**: where lexical, graph, and semantic results are combined, a fusion method (e.g., reciprocal rank fusion) produces the final ranked context handed to the agent.[^31][^26]

This ordering — lexical first, graph traversal bounded and seeded rather than open-ended, vector search as a fallback — is proposed specifically to prevent the "hundreds of hops" failure mode while still catching paraphrased queries that grep alone would miss.

## Component 5: Learning and Graph Evolution (Ongoing Ingestion)

Because new documents will continue to arrive after the system is live, the ingestion-to-graph pipeline is proposed to be incremental by default, not batch-rebuilt:

- New documents are processed individually and their extracted entities/relationships are checked against the existing graph rather than triggering a full re-index.[^19][^20]
- Contradictions or updates (a new AGL document changing a previously documented GL fact) are handled by marking the older fact as superseded — with its provenance preserved — rather than deleting it, so the system retains a full history of how understanding of a feature evolved over time.[^18][^19]
- The same schema-evolution and governance step used during initial ingestion (see Component 2a) applies continuously, so the graph's vocabulary of node/edge types keeps growing as genuinely new kinds of information appear in later documents.[^32][^4]

## Component 6: Exposure Layer (MCP Server)

Regardless of which specific storage/retrieval technologies are ultimately chosen, the plan is to expose the knowledge engine through an MCP (Model Context Protocol) server, so any compatible AI agent can query it without custom integration work. Proposed tool-level capabilities (subject to change) include: lexical search, bounded neighborhood/graph lookup with an explicit hop-limit parameter, and provenance lookup for any given fact — designed so that agents cannot accidentally trigger unbounded, slow traversal.[^33][^7][^6]

## Summary of Open Decisions

This document intentionally leaves several implementation choices open, to be resolved as the project develops:

| Area | What's undecided |
|---|---|
| Graph storage | Which graph database, and whether it should host vector properties natively rather than using a separate vector store |
| Schema governance | How much human review gates new node/edge types before they're merged into the live graph |
| Alias management | How synonyms/paraphrases (e.g., "sensor feature" vs. "collision avoidance module") get linked so lexical search doesn't miss them |
| Context graph depth | Whether to expand beyond provenance/causal tagging into full decision-trace modeling |
| Conflict resolution | The tie-breaking rule when GL and AGL documents genuinely conflict rather than one simply superseding the other |

Each of the components above is presented as a candidate part of the eventual solution, chosen because it directly addresses one of the stated requirements — structure-preserving ingestion, schema-free/evolving representation, cross-region causal and contextual mapping, fast bounded retrieval, and continuous learning — not because it is the final, committed architecture.

---

## References

1. [AI Memory vs RAG vs Knowledge Graph: Enterprise Guide ...](https://atlan.com/know/ai-memory-vs-rag-vs-knowledge-graph/) - RAG handles broad document retrieval, memory handles session continuity and personalization, and kno...

2. [LLMs Power Real-Time Knowledge Graphs for Documents](https://www.linkedin.com/posts/akash-g-7a5224246_real-time-knowledge-graph-for-documents-with-activity-7405685491817152512-sRNq) - Real-Time Knowledge Graphs for Documents — Powered by LLMs Just came across a solid, end-to-end impl...

3. [RAG vs Knowledge Graphs vs Tabular Models](https://www.mindstudio.ai/blog/rag-vs-knowledge-graphs-vs-tabular-models-agent-memory) - RAG is easier to set up; knowledge graphs handle multi-hop reasoning better. Many production agents ...

4. [DIAL-KG: Schema-Free Incremental Knowledge Graph ...](https://arxiv.org/html/2603.20059v1) - This retrieval-augmented generation ensures that new extractions remain consistent with the evolving...

5. [AutoSchemaKG: Autonomous Knowledge Graph ...](https://aclanthology.org/2026.acl-long.942.pdf) - by J Bai · 2026 · Cited by 39 — AutoSchemaKG eliminates the need for predefined schemas in knowledge...

6. [Introducing the Model Context Protocol](https://www.anthropic.com/news/model-context-protocol) - The architecture is straightforward: developers can either expose their data through MCP servers or ...

7. [What is Model Context Protocol (MCP)? A guide](https://cloud.google.com/discover/what-is-model-context-protocol) - Introduced by Anthropic in November 2024, MCP provides a secure and standardized "language" for LLMs...

8. [Multimodal RAG: 5 Stages to Extract Meaning from PDFs](https://www.linkedin.com/posts/naman-goyal1_decoding-a-multimodal-pipeline-activity-7486627425003462656-rA-6) - A robust multimodal ingestion flow has five stages. 1. Inspect the PDF For each page, detect native ...

9. [Introducing the Document Parser for RAG](https://contextual.ai/blog/document-parser-for-rag/) - Today, we're excited to introduce our document parser that enables enterprise AI agents to navigate ...

10. [Multimodal RAG: Retrieving from Images, PDFs, and Tables](https://tensoria.fr/en/blog/multimodal-rag-images-pdfs-tables) - This article covers the full engineering stack for multimodal RAG in 2026: the three architectural p...

11. [Contextual Retrieval in AI Systems](https://www.anthropic.com/engineering/contextual-retrieval) - Explore how Anthropic enhances AI systems through advanced contextual retrieval methods. Learn about...

12. [Contextual retrieval in Anthropic using Amazon Bedrock ...](https://aws.amazon.com/blogs/machine-learning/contextual-retrieval-in-anthropic-using-amazon-bedrock-knowledge-bases/) - Contextual retrieval enhances traditional RAG by adding chunk-specific explanatory context to each c...

13. [LLM-empowered knowledge graph construction: A survey](https://arxiv.org/html/2510.20345v1) - They lay the groundwork for continual, self-updating knowledge graph construction where extraction a...

14. [Understanding Context Graphs](https://trustgraph.ai/guides/key-concepts/context-graphs/) - A context graph is a knowledge graph purpose-built for AI agents. knowledge into dynamic, trustworth...

15. [Context Graphs: The $1 Trillion AI Backbone Enterprises](https://amnic.com/blogs/context-graphs) - In simple terms, a context graph is the memory and reasoning layer for AI. It helps AI systems under...

16. [Contexts graphs, AI memory, and enterprise knowledge](https://www.infoworld.com/article/4156909/contexts-graphs-ai-memory-and-enterprise-knowledge-are-decision-traces-enough.html) - It introduces the new concept of a “context graph,” a knowledge graph designed to capture a new AI p...

17. [Context Graphs: The Missing Layer Between AI Agents and ...](https://airealizednow.substack.com/p/context-graphs-the-missing-layer) - Context graphs are not academic. They address four board-level realities of AI deployment: auditabil...

18. [A Temporal Knowledge Graph Architecture for Agent Memory](https://arxiv.org/html/2501.13956v1) - In this paper, we introduce Zep [5] , a memory layer service powered by Graphiti [6] , a dynamic, te...

19. [Graphiti: Knowledge graph memory for an agentic world](https://neo4j.com/blog/developer/graphiti-knowledge-graph-memory/) - Zep AI's Graphiti framework introduces a flexible, real-time memory layer built on temporally aware ...

20. [Temporal Agents with Knowledge Graphs](https://developers.openai.com/cookbook/examples/partners/temporal_agents_with_knowledge_graphs/temporal_agents) - A temporally-aware knowledge graph allows you to go beyond static fact lookup. It enables richer ret...

21. [Is grep all you need? Lexical VS Sematic Search for Agents](https://www.llamaindex.ai/blog/is-grep-all-you-need-lexical-vs-sematic-search-for-agents) - Lexical search with grep is fast and precise, but it breaks down at enterprise scale. Learn when to ...

22. [Vector DB vs Knowledge Graph in 2026: Pick for RAG](https://futureagi.com/blog/vector-databases-knowledge-graphs-rag-2025/) - All three combine vector retrieval with graph structure. They usually do not remove the need for emb...

23. [Knowledge Graph vs. vector database for enterprise RAG](https://k-ai.ai/en/news/knowledge-graph-vs-vector-rag-neural-semantic-graph/) - Knowledge Graph vs. vector database for enterprise RAG ... with graph activated only when deep reaso...

24. [Vector Database vs. Knowledge Graph for AI Agent Memory](https://atlan.com/know/vector-database-vs-knowledge-graph-agent-memory/) - Enterprise data agents need a governed metadata graph — neither vector stores nor knowledge graphs e...

25. [Agentic Search: How Coding Agents Find the Right Code](https://www.morphllm.com/agentic-search) - Agentic search is an AI search paradigm where a model autonomously plans and executes multi-step sea...

26. [Hybrid Search in AI: Vectors, Graphs & Keywords Combined](https://www.falkordb.com/blog/what-is-hybrid-search-in-ai/) - Learn what hybrid search in AI is and how combining vector, graph, and keyword search improves retri...

27. [Hybrid RAG in the Real World: Graphs, BM25, and the End ...](https://community.netapp.com/t5/Tech-ONTAP-Blogs/Hybrid-RAG-in-the-Real-World-Graphs-BM25-and-the-End-of-Black-Box-Retrieval/ba-p/464834) - BM25 (or full text search) and entity-aware retrieval can deliver graph-like behavior using tooling ...

28. [Retrieval-Augmented Generation with Graphs (GraphRAG)](https://arxiv.org/html/2501.00309v2) - GraphRAG employs graph traversal methods (e.g., entity linking and BFS/DFS) and graph-based encoders...

29. [Linear, CPU-Only Graph Retrieval for Multi-Hop QA](https://arxiv.org/html/2602.23372v1) - The results characterize when CPU-friendly graph retrieval helps multi-hop recall and when strong le...

30. [How We Built a 4-Way Hybrid Search System That Actually ...](https://hindsight.vectorize.io/blog/2026/03/27/parallel-hybrid-search) - Sequential async queries were killing our retrieval latency. Here's how we built a true 4-way parall...

31. [Hybrid Search Guide: Vectors & Full-Text (April 2026)](https://supermemory.ai/blog/hybrid-search-guide) - Production hybrid adds ~6ms latency but 1.4x storage footprint; native support now exists in Qdrant,...

32. [Agentic Deep Graph Reasoning Yields Self-Organizing ...](https://arxiv.org/html/2502.13025v1) - Knowledge graphs are one way to organize relational understanding of the world. They have grown from...

33. [Code execution with MCP: building more efficient AI agents](https://www.anthropic.com/engineering/code-execution-with-mcp) - The Model Context Protocol (MCP) is an open standard for connecting AI agents to external systems. C...

