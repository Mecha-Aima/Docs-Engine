# Schema Governance and Entity Resolution

This file is workflow guidance for operating a Graphiti-backed graph responsibly as it grows — it's less "here's a Graphiti API" and more "here's how to not let an automated, LLM-driven extraction pipeline quietly corrupt a graph people are relying on."

## How Graphiti resolves entities by default

When new episodes are ingested, Graphiti checks whether an extracted entity already exists in the graph (so "Jane" mentioned in episode 50 gets merged with "Jane" from episode 3, rather than creating a duplicate node). This resolution is driven by **semantic similarity of entity names and summaries** — it's an embedding/LLM-based judgment call, not exact-string matching, which is exactly why it catches some paraphrasing but not all of it.

The place this most visibly breaks down: two different regions, teams, or authors describing the same underlying thing in genuinely different vocabulary — "collision avoidance module" in one document, "proximity-based intersection sensor" in another. Semantic similarity of the *names* may not be close enough for Graphiti's default resolution to merge them, even though a human reading both documents would recognize them as the same capability. This isn't a bug to work around with a different search call — it's the actual hard problem in the project, and it needs an explicit strategy.

## Governance workflow for new types

Open extraction (no prescribed types, or extraction that falls outside your predicted `edge_type_map`) will surface entity/edge shapes you didn't anticipate. Treat this as a review queue, not an auto-merge:

1. **Log, don't silently accept.** Every entity or edge type that shows up outside your enforced vocabulary is worth recording (which episode produced it, what it looked like) so a person can review a batch periodically rather than one-off.
2. **Review before promotion, especially early.** For roughly the first few hundred documents — while you're still learning what shapes of new types actually appear in your corpus — keep a human in the loop before a new type becomes part of the enforced schema (added to your Pydantic `entity_types`/`edge_types` dict). A bad automatic promotion (a one-off typo or a genuinely unique document treated as a new recurring category) is more damaging to trust in the graph than the friction of a review step.
3. **Revisit automation once you have a track record.** After enough reviewed cycles, you'll know which kinds of new types are usually legitimate vs. noise — that's the point to consider loosening the review requirement, not before.

## Cross-namespace / cross-region entity resolution strategy

Plan for this in layers, cheapest and most reliable first:

1. **Manually curated alias/synonym list**, seeded from known naming differences you already know about (e.g. from talking to the teams that write the source documents). Check incoming entity names against this list *before* falling back to semantic matching — an explicit alias is more trustworthy than an embedding similarity score.
2. **Graphiti's default semantic resolution** as the second pass — it will catch some of what your alias list missed, especially close paraphrasing.
3. **Periodic human review of low-confidence automatic merges.** If your extraction/resolution pipeline exposes a similarity score, flag merges below a threshold for review rather than accepting them silently. Bias toward **under-merging**: two distinct features incorrectly treated as one is worse for a support-facing or decision-facing tool than two identical features that stay separate a little longer than ideal — a missed merge is fixable later with more data; a false merge has already contaminated every fact derived from it.

## A practical checkpoint before trusting the graph

Before treating extraction quality or resolution quality as "done," validate the specific failure modes that matter for your domain on **real data**, not synthetic examples:

- Feed in 15–20 real chunks and manually check whether custom entity/edge types extracted as expected
- Hand-craft one deliberate contradiction (the same fact stated two different ways, as if updated) and confirm it triggers the temporal behavior you expect — not just "some edge closed," but the *right* edge
- Try one known cross-region/cross-vocabulary alias pair and see whether default resolution catches it or needs your alias list

This is a small, cheap validation pass, and it's the point where "will this approach actually work for my data" gets answered — much cheaper to find out here than after a large ingestion run.
