# Search Recipes, Reranking, and Filters — Full Reference

## `SearchConfig` shape

`graphiti._search(query, config: SearchConfig)` returns a `SearchResults` object with `.nodes`, `.edges`, and `.communities`. `SearchConfig` itself has four fields: an overall `limit`, plus one sub-config each for edges, nodes, and communities. Hand-building this is fiddly — start from a recipe in `graphiti_core.search.search_config_recipes` and `.model_copy(deep=True)` before mutating (recipes are shared module-level objects; mutating one in place risks bleeding into other code using the same import).

## All 15 recipes

| Recipe | What it does |
|---|---|
| `COMBINED_HYBRID_SEARCH_RRF` | Hybrid search with RRF reranking over edges, nodes, **and** communities together |
| `COMBINED_HYBRID_SEARCH_MMR` | Same, with MMR reranking |
| `COMBINED_HYBRID_SEARCH_CROSS_ENCODER` | Full-text + similarity + BFS search with cross-encoder reranking, over edges/nodes/communities |
| `EDGE_HYBRID_SEARCH_RRF` | Hybrid search over edges only, RRF reranking |
| `EDGE_HYBRID_SEARCH_MMR` | Hybrid search over edges only, MMR reranking |
| `EDGE_HYBRID_SEARCH_NODE_DISTANCE` | Hybrid search over edges, reranked by graph distance to a center node |
| `EDGE_HYBRID_SEARCH_EPISODE_MENTIONS` | Hybrid search over edges, reranked by episode-mention frequency |
| `EDGE_HYBRID_SEARCH_CROSS_ENCODER` | Hybrid search over edges, cross-encoder reranking |
| `NODE_HYBRID_SEARCH_RRF` | Hybrid search over nodes only, RRF reranking |
| `NODE_HYBRID_SEARCH_MMR` | Hybrid search over nodes only, MMR reranking |
| `NODE_HYBRID_SEARCH_NODE_DISTANCE` | Hybrid search over nodes, reranked by graph distance to a center node |
| `NODE_HYBRID_SEARCH_EPISODE_MENTIONS` | Hybrid search over nodes, reranked by episode-mention frequency |
| `NODE_HYBRID_SEARCH_CROSS_ENCODER` | Hybrid search over nodes, cross-encoder reranking |
| `COMMUNITY_HYBRID_SEARCH_RRF` | Hybrid search over communities, RRF reranking |
| `COMMUNITY_HYBRID_SEARCH_MMR` | Hybrid search over communities, MMR reranking |
| `COMMUNITY_HYBRID_SEARCH_CROSS_ENCODER` | Hybrid search over communities, cross-encoder reranking |

Pick by two axes independently: **what you're searching for** (edges/nodes/communities/combined) and **how you want it ranked** (RRF/MMR/node-distance/episode-mentions/cross-encoder). Most everyday queries want `EDGE_HYBRID_SEARCH_RRF` (which is close to what `graphiti.search()` does under the hood) or `NODE_HYBRID_SEARCH_RRF` when you specifically want entities back rather than facts.

## Reranking approaches, in plain terms

**Reciprocal Rank Fusion (RRF)** — combines results from multiple retrieval algorithms (BM25, semantic) by converting each algorithm's rank into a reciprocal score (`1/rank`) and summing across algorithms. No extra model call, cheap, and the sensible default — it leverages the complementary strengths of lexical and semantic matching without needing a judgment call from an LLM.

**Maximal Marginal Relevance (MMR)** — balances relevance against diversity by iteratively picking results that are relevant to the query *and* dissimilar to results already chosen, reducing redundancy. Reach for this when a query could plausibly return five near-duplicate facts and you want coverage of different aspects instead.

**Cross-encoder** — jointly encodes the query and each candidate result together (rather than encoding them separately and comparing embeddings), generally the most accurate ranking of the three, at the cost of an extra model call per candidate. Graphiti ships three cross-encoder clients:
- `OpenAIRerankerClient` (default) — uses an OpenAI model's `logprobs` to classify relevance and rank by that
- `GeminiRerankerClient` — same boolean-classification-via-logprobs approach, using Gemini, tuned for cost-effective/low-latency reranking
- `BGERerankerClient` — uses `BAAI/bge-reranker-v2-m3` locally; requires `sentence_transformers` installed

Reach for a cross-encoder when ranking quality matters more than latency/cost — a support-facing "does this exist" query where a wrong top result actively misleads someone is a better candidate than a bulk background job.

## `SearchFilters`

Scope search to specific custom types:

```python
from graphiti_core.search.search_filters import SearchFilters

# Only these entity types come back
results = await graphiti.search_(query="Who works at tech companies?",
                                   search_filter=SearchFilters(node_labels=["Person", "Company"]))

# Only these edge types come back
results = await graphiti.search_(query="Tell me about business relationships",
                                   search_filter=SearchFilters(edge_types=["Employment", "Partnership"]))
```

This composes with recipes and `group_id` scoping — filtering by type doesn't replace partition scoping, they're independent constraints you can combine.

## Basic search vs. configurable search — when to reach for which

`graphiti.search(query)` and `graphiti.search(query, center_node_uuid=...)` cover the two most common patterns (broad hybrid retrieval; entity-focused reranking) and return edges directly — reach for these first. Drop to `graphiti._search()` with an explicit recipe when you need: node or community results instead of edges, MMR/cross-encoder reranking instead of RRF, or type-filtered results via `SearchFilters`. Don't default to the low-level call out of habit — it's more configurable but also more to get wrong, and the two convenience methods cover the majority of real queries.
