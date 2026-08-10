---
name: graphiti-knowledge-graph
description: 'Design and build knowledge graphs with Graphiti (graphiti-core), the open-source temporal graph engine for AI agents. Use this whenever the user is modeling entities and edges, defining custom Pydantic entity/edge types, choosing group_id namespaces, handling contradicting or updated facts (e.g. a newer document overriding an older one), building communities, or designing a graph schema meant to be backed by Graphiti — even if they just say "graph schema", "entity types", "temporal knowledge graph", or describe a domain to model without naming Graphiti directly. Covers the full graphiti-core module: installation, providers, the Graphiti class, nodes/edges, custom ontologies, temporal fact invalidation, and communities.'
---

# Graphiti — Knowledge Graph Modeling

This skill covers designing and building the **graph itself** with [Graphiti](https://github.com/getzep/graphiti) (`pip install graphiti-core`, Apache 2.0): what entities and edges to model, how to define custom types, how temporal fact management works, and how to namespace and cluster the graph. It's one of three companion skills — pair it with `graphiti-contextual-mapping` for turning raw documents into episodes, and `graphiti-retrieval` for querying the graph and exposing it over MCP.

## Why Graphiti, in one paragraph

Most "knowledge graph" tooling forces a schema decision up front and then breaks the moment real data doesn't fit it. Graphiti inverts this: it extracts entities and relationships with an LLM call as data arrives (no fixed schema required), but lets you *optionally* pin down specific types with Pydantic models where structure genuinely helps. Every fact carries a validity window rather than being silently overwritten — when new information contradicts an old fact, Graphiti closes the old edge's time range instead of deleting it, so "what's true now" and "what was true on date X" are both always queryable. This is the single feature that makes Graphiti fit problems like tracking a document that gets superseded by a later revision, without you having to build that mechanism yourself.

## Setup

```bash
pip install graphiti-core                    # Neo4j backend (default)
pip install graphiti-core[falkordb]           # or FalkorDB — see note below
```

Requirements: Python 3.10+, a graph database (Neo4j 5.26+, FalkorDB 1.1.2+, or Amazon Neptune), and an LLM provider key. Graphiti defaults to OpenAI for both extraction and embeddings but Anthropic, Gemini, Groq, and Azure OpenAI are all supported as first-class clients — see `references/providers.md` for the exact client wiring for each.

**Choosing a database:** self-hosted Neo4j Community Edition (free, single-node, huge ecosystem) or FalkorDB (Redis-based, free for self-hosting, native vector index, generally lower query latency, and what the Graphiti MCP server uses by default). Both run as a single Docker container and speak enough of a common protocol that switching later is low-effort. Prefer a managed free tier only if you specifically want to avoid running Docker — managed free tiers cap node/relationship counts, which self-hosting doesn't.

```python
from graphiti_core import Graphiti

graphiti = Graphiti("bolt://localhost:7687", "neo4j", "password")
await graphiti.build_indices_and_constraints()  # once, at setup
...
await graphiti.close()
```

`SEMAPHORE_LIMIT` (env var, default 10) controls ingestion concurrency and directly trades off against your LLM provider's rate limit — see `references/providers.md` for tuning it per-provider.

## The four things a context graph stores

| Component | What it is |
|---|---|
| **Entities** (nodes) | People, products, policies, concepts — with an LLM-written summary that evolves as new episodes mention them |
| **Facts / relationships** (edges) | `(Entity) —[relationship]→ (Entity)` triplets, each with a `fact` string and a temporal validity window |
| **Episodes** (provenance) | The raw ingested unit — every entity and edge traces back to the episode(s) that produced it |
| **Custom types** (ontology) | Developer-defined entity/edge Pydantic models, layered on top of open extraction |

Design your graph by deciding what goes in each of these four buckets *before* writing extraction code — the temptation is to jump straight to Pydantic models, but the group_id and temporal decisions (below) usually matter more for whether the graph answers the questions you actually need it to answer.

## Deciding your entity and edge types

Graphiti will extract entities and relationships with no schema at all ("learned ontology") — this is a legitimate choice for exploratory or small projects. But for anything you're relying on to answer domain questions reliably, define **prescribed** types: Pydantic models that both constrain what the LLM extracts and give you structured attributes to filter and query on later.

**Keep the schema smaller than it feels like it should be.** The natural failure mode is over-modeling: creating a new entity type for every noun in your domain (`SafetyFeature`, `FinancialFeature`, `LoanFeature`...) when a `subtype` string property on one `Capability` type would capture the same distinction without a schema migration every time a new sub-category shows up. Reserve a new *entity type* for things that are structurally different (a `Document` is not a `Product`); reserve a new *property* for things that are the same kind of thing but differ by category or lifecycle stage.

```python
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime

class Capability(BaseModel):
    """A functional capability or feature of a product or system."""
    subtype: Optional[str] = Field(None, description="Domain sub-category, e.g. 'safety_feature', 'financial_module'")
    description: Optional[str] = Field(None, description="What the capability does")

class Document(BaseModel):
    """A source document — a spec, report, contract, or release note."""
    lifecycle_stage: Optional[str] = Field(None, description="e.g. 'draft', 'final', 'GL', 'AGL', 'hotfix'")
    region: Optional[str] = Field(None, description="Region or business unit the document originates from")

class Supersedes(BaseModel):
    """One document, fact, or version replaces an earlier one."""
    reason: Optional[str] = Field(None, description="Why the newer version supersedes the older one")
```

This is exactly the pattern for the GL/AGL, multi-region case from the implementation plan: **lifecycle stage and region are properties, not node types.** A `lifecycle_stage` field on `Document` handles "GL vs AGL" the same way it would later handle "draft policy vs final policy" for a completely different customer — no schema change needed when the vocabulary shifts. Region lives in `group_id` (see below), never as a node type, so a new market is a new namespace, not a new type.

Pass types to `add_episode` (full mechanics — extraction process, `edge_type_map`, filtering by type — in `references/entity-edge-types.md`):

```python
entity_types = {"Capability": Capability, "Document": Document}
edge_types = {"Supersedes": Supersedes}
edge_type_map = {
    ("Document", "Document"): ["Supersedes"],
    ("Entity", "Entity"): ["RELATED_TO"],  # fallback for anything unexpected
}

await graphiti.add_episode(
    name="...", episode_body="...", source=EpisodeType.text,
    source_description="...", reference_time=datetime.now(),
    entity_types=entity_types, edge_types=edge_types, edge_type_map=edge_type_map,
)
```

Always include an `("Entity", "Entity")` fallback mapping — without it, entity pairs that don't match your explicit map still get captured, just as a generic `RELATES_TO` edge instead of being dropped. One honest "unclassified but real" edge beats silently losing a relationship because it didn't fit a predicted type.

**Protected attribute names** you cannot reuse on a custom entity type: `uuid`, `name`, `group_id`, `labels`, `created_at`, `summary`, `attributes`, `name_embedding`. Full naming conventions and model-design best practices are in `references/entity-edge-types.md`.

## Temporal facts and the supersession problem

This is Graphiti's core mechanism and the reason to reach for it over a plain vector store or a schema-first graph DB. Every edge is bi-temporal: it has `valid_at` / `invalid_at` (when the fact was true in the world) as well as creation/expiration bookkeeping. When Graphiti ingests a new episode that contradicts an existing fact about the same entities, it **closes the old edge's validity window instead of deleting it** — so a query for "what's true now" only returns live edges, but a query for "what did we believe on date X" still finds the old one.

This gets you automatic fact updates, but it does **not** decide your business policy for what "supersedes" means when two documents genuinely conflict rather than one simply extending the other. That's a decision only you can make, and it should be explicit rather than left to Graphiti's default resolution:

- **Default-safe policy:** treat the newer document as authoritative (closes the older edge), but mark the older fact `disputed` (a custom attribute) rather than letting it disappear from view — both remain queryable with their source document. Validate this against real conflicting documents before treating it as final; it's a starting point, not a law of physics.
- If you need a stricter audit trail (who approved a change, and why), that's beyond what Graphiti's temporal edges give you for free — plan a separate `Event`/`Approval` entity if you actually need it, rather than trying to overload the temporal fields.

`references/temporal-model.md` covers the exact fields, how invalidation is triggered, and worked examples of the "AGL supersedes GL but stays visible" pattern.

## Namespacing with `group_id`

Every node and edge can carry a `group_id`. Nodes/edges that share one form an isolated sub-graph you can query independently — this is namespacing, not a property you filter after the fact. Use it for genuine partitions: regions, tenants, environments (dev/staging/prod), or business domains. It is *not* for lifecycle stage, category, or anything that should stay queryable across the partition boundary — those are properties.

```python
await graphiti.add_episode(..., group_id="region_uk")

# Scoped query
results = await graphiti.search(query, group_id="region_uk")

# Cross-partition: query each group_id and merge in application code —
# Graphiti does not have a single "search everywhere" call; the fan-out is yours.
```

The "does this feature exist anywhere in the company" cross-region question from the implementation plan is exactly a cross-`group_id` query: search the caller's region first, and if nothing turns up, iterate the other known `group_id`s and report which one had it. Build this as a small wrapper function (or an MCP tool — see `graphiti-retrieval`), not as a Graphiti built-in, because there isn't one.

**Don't over-partition.** Each `group_id` is a genuinely separate graph — cross-namespace entity resolution and search both become your problem to solve at the application layer (see `references/schema-governance.md`). Pick the coarsest partition that still gives you real isolation.

## Communities: higher-level structure for free

Once your graph has some size, `await graphiti.build_communities()` runs the Leiden algorithm to group strongly-connected entities and generates a summary of what each cluster is about — useful for "give me the big picture" queries without hand-building a topic taxonomy. Communities update incrementally as new episodes arrive if you pass `update_communities=True` to `add_episode`, but periodic full rebuilds (which replace all existing communities) give better grouping than incremental updates alone. Rebuilding is cheap relative to re-ingestion — do it on a schedule, not just once.

## Schema governance — don't automate this too early

Open extraction will surface entity and edge types you didn't predict. Graphiti happily stores them; the question is whether you let them straight into your enforced vocabulary. **Log new types and review them before promoting them**, at least for the first few hundred documents — a bad automatic merge (two different features silently treated as one) is much more damaging to trust in the graph than a slower rollout. This matters especially for cross-region entity resolution: Graphiti's default resolution uses semantic similarity of names/summaries, which catches some naming differences across regions but not all of them (e.g. "collision avoidance module" vs. "proximity-based intersection sensor"). Bias toward *under*-merging — a missed merge is recoverable later; a false merge quietly corrupts the graph. Full governance workflow, alias-list seeding, and low-confidence-merge review in `references/schema-governance.md`.

## Common mistakes

- **Modeling lifecycle/region/domain-nuance as node types.** This is the single biggest schema mistake for enterprise-document graphs — it forces a redesign every time the business adds a market or a lifecycle stage. Use properties (`references/entity-edge-types.md`).
- **Skipping the `("Entity", "Entity")` fallback in `edge_type_map`.** Silently drops real relationships that don't match a predicted pair.
- **Treating `group_id` as a filter instead of a partition.** If you need cross-partition queries regularly, you're either over-partitioned or need application-level fan-out — plan for it explicitly.
- **Assuming temporal invalidation encodes your conflict policy.** It only tells you a newer fact replaced an older one — *what that means for your domain* (silently gone vs. disputed-but-visible) is a decision you must make and encode yourself.
- **Auto-promoting every LLM-proposed type into the enforced vocabulary.** Fine for a prototype, risky once the graph is something people trust.

## Reference files

- `references/entity-edge-types.md` — full custom-type mechanics: extraction/validation process, `edge_type_map` strategy, `excluded_entity_types`, naming conventions, migration guidance
- `references/temporal-model.md` — bi-temporal fields, invalidation triggers, GL/AGL-style supersession patterns worked in detail
- `references/namespacing-and-communities.md` — `group_id` deep dive, multi-tenant patterns, communities/Leiden mechanics
- `references/schema-governance.md` — governance workflow, cross-namespace entity resolution, alias-list seeding
- `references/providers.md` — LLM/embedder/reranker client setup for OpenAI, Anthropic, Gemini, Groq, Azure OpenAI, and local models; `SEMAPHORE_LIMIT` tuning
