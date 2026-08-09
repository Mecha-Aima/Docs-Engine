# Temporal Fact Management — Deep Dive

## The core idea

Every extracted relationship (`EntityEdge`) carries a `fact` string plus temporal fields describing its validity window: when the fact became true and when (if ever) it stopped being true. When Graphiti ingests new information that contradicts an existing edge between the same entities, it **closes the old edge's validity interval — it does not delete the edge.** Both of these remain answerable without any extra modeling on your part:

- "What's true right now?" — filter to edges with no closed validity window
- "What was true as of 2024-06-01?" — filter to edges whose window covers that date, regardless of whether they're still open today

This is what search results expose directly: when you inspect an `EntityEdge` from a search result you'll find `valid_at` / `invalid_at` fields (populated when the episode's `reference_time` and the extraction give Graphiti enough to infer them) alongside the fact text and the source/target node UUIDs.

## What triggers invalidation

Invalidation happens during ingestion, when Graphiti resolves newly-extracted edges against existing ones on the same entity pair. If the new edge is recognized as being about "the same underlying fact" but with different content (a changed value, a changed status), the old edge's window is closed as of the new episode's `reference_time`. This recognition is driven by the same entity-resolution machinery that dedupes nodes — semantic similarity of the fact content, not an exact string match — so a rephrased fact about the same thing will still trigger invalidation; a fact about a genuinely different thing (even if superficially similar) generally won't.

**This mechanism has no concept of your business policy.** Graphiti will happily close an edge that you consider "disputed rather than settled," or leave two edges both open when you'd have wanted one to explicitly supersede the other with a note about why. Treat automatic invalidation as the plumbing, not the policy.

## Worked pattern: GL/AGL-style document supersession

This is the pattern from an enterprise-documentation use case where a "Go Live" (GL) document is later updated or corrected by an "After Go Live" (AGL) document, and you don't want the correction to silently erase the earlier claim — you want both visible, with the newer one marked authoritative.

**Modeling choice:** put lifecycle stage on the `Document` entity as a property, not as a separate node type or a `group_id` (see the main SKILL.md and `namespacing-and-communities.md` for why). Use a dedicated edge type for the supersession relationship itself, distinct from Graphiti's automatic edge invalidation — this gives you an explicit, queryable relationship in addition to whatever temporal invalidation happens naturally.

```python
class Document(BaseModel):
    """A source document."""
    lifecycle_stage: Optional[str] = Field(None, description="'GL' or 'AGL' (or equivalent: draft/final, release/hotfix)")
    region: Optional[str] = Field(None, description="Originating region or business unit")

class Supersedes(BaseModel):
    """One document/fact explicitly replaces an earlier one."""
    reason: Optional[str] = Field(None, description="Why the newer version supersedes the older one")
    disputed: Optional[bool] = Field(None, description="True if the superseded fact should stay visible as disputed rather than closed")
```

**Recommended default policy** (validate against real conflicting documents before treating as final):

1. An AGL fact supersedes a conflicting GL fact by default.
2. The superseded GL fact is marked `disputed` (a property on the edge or a linked note) rather than being allowed to silently disappear from default search results.
3. Both remain visible with their source document when the entity or topic is queried directly — don't filter disputed facts out of `search()` results; surface them with a marker so a human or downstream agent can see the conflict existed.
4. Full decision-trace/audit modeling ("who approved this change, and why") is a different, larger capability than fact provenance. If you need it, model it explicitly (an `Event`/`Approval` entity linked to the `Document`) — don't try to stretch Graphiti's temporal edges to carry approval workflow, they're not built for that.

## Point-in-time queries

Because invalidation preserves history instead of deleting it, "what did we believe on date X" is a real, supported query pattern — it just requires filtering search results by the temporal window yourself (Graphiti's search returns the `valid_at`/`invalid_at` fields on each result; there isn't a separate "as of" search call). If you need this as a first-class product feature (e.g. "show me this fact's history"), plan to query broadly and filter/sort by the temporal fields in application code, not to find a single built-in recipe that does it for you.

## Practical implications for chunk size and episode design

Temporal invalidation operates at the level of *edges Graphiti resolves against each other*, which means how you chunk a document affects how cleanly supersession works. If a GL document's claim and the AGL document's correction end up in episodes that are ingested far apart in time with very different surrounding context, entity/edge resolution has less to work with when deciding "is this the same fact, updated." Keep the entity naming consistent across GL and AGL episodes (same product/capability name, not a rephrased version) and make sure both episodes' `reference_time` reflects the actual document date, not the ingestion date — otherwise your temporal windows describe when you *ingested* the facts, not when they were *true*, which quietly breaks point-in-time queries.
