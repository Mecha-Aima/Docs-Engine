# Custom Entity and Edge Types — Full Mechanics

## Defining types

Both entity types and edge types are plain Pydantic `BaseModel`s. The docstring and each `Field(description=...)` are not decoration — they go straight into the extraction prompt, so treat them as instructions to the LLM, not internal documentation.

```python
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime

class Person(BaseModel):
    """A person entity with biographical information."""
    age: Optional[int] = Field(None, description="Age of the person")
    occupation: Optional[str] = Field(None, description="Current occupation")

class Employment(BaseModel):
    """Employment relationship between a person and company."""
    position: Optional[str] = Field(None, description="Job title or position")
    start_date: Optional[datetime] = Field(None, description="Employment start date")
    is_current: Optional[bool] = Field(None, description="Whether employment is current")
```

## Wiring types into ingestion

```python
entity_types = {"Person": Person, "Company": Company, "Product": Product}
edge_types = {"Employment": Employment, "Investment": Investment, "Partnership": Partnership}

edge_type_map = {
    ("Person", "Company"): ["Employment"],
    ("Company", "Company"): ["Partnership", "Investment"],
    ("Person", "Person"): ["Partnership"],
    ("Entity", "Entity"): ["Investment"],   # applies to ANY entity type pair — fallback slot
}

await graphiti.add_episode(
    name="Business Update",
    episode_body="Sarah joined TechCorp as CTO in January 2023 with a $200K salary. "
                 "TechCorp partnered with DataCorp in a $5M deal.",
    source_description="Business news",
    reference_time=datetime.now(),
    entity_types=entity_types,
    edge_types=edge_types,
    edge_type_map=edge_type_map,
)
```

If an entity pair isn't covered by `edge_type_map` at all, Graphiti does **not** drop the relationship — it falls back to a generic `RELATES_TO` edge. This is different from *excluding* a type (below), which does drop it. Always keep at least one broad `("Entity", "Entity")` mapping as an explicit catch-all so genuinely unexpected-but-real relationships land somewhere typed and reviewable, rather than blending into the generic fallback pool where they're harder to audit later.

## What happens step by step

**Entity extraction:**
1. Graphiti extracts entities from the episode text and classifies them against your custom types
2. Each candidate is validated against the matching Pydantic model
3. Custom attributes are populated from the text (best-effort — fields you didn't get text support for stay `None`, which is why every custom field should be `Optional`)
4. Entities are stored with their custom attributes on the node

**Edge extraction:**
1. Graphiti identifies relationships between the entities it just extracted
2. The entity types on each side of a candidate relationship, plus your `edge_type_map`, decide which edge type(s) are eligible
3. For a custom edge type, additional attributes are extracted from surrounding context
4. Attributes are validated against the edge's Pydantic model, then stored

## Excluding types from extraction

```python
await graphiti.add_episode(
    ...,
    entity_types=entity_types,
    excluded_entity_types=["Person"],  # Person entities will NOT be extracted from this episode
)
```

Useful when a specific document is known not to contain a given entity type and you want to save extraction calls / reduce noise, rather than relying on the type just not matching anything.

## Filtering search by type

```python
from graphiti_core.search.search_filters import SearchFilters

search_filter = SearchFilters(node_labels=["Person", "Company"])
results = await graphiti.search_(query="Who works at tech companies?", search_filter=search_filter)

search_filter = SearchFilters(edge_types=["Employment", "Partnership"])
results = await graphiti.search_(query="Tell me about business relationships", search_filter=search_filter)
```

## Schema evolution

You can add new attributes to an existing type at any time without breaking previously-ingested nodes — old nodes keep their original attribute set, new ingestion picks up the new fields. There is no in-place migration step for existing nodes; if you need historical data reclassified under a *new type* (not just a new attribute), the only path is re-ingesting that data into a new graph with the type set applied from the start. Plan for this: it's cheap to add an attribute, expensive to change your mind about what counts as an entity type.

## Best practices (from Graphiti's own docs)

**Model design**
- Give every field a specific, actionable `description` — this is prompt content, be as precise as you'd be instructing a person
- Make custom attributes `Optional` — information won't always be present in the text
- Use specific types (`datetime`, `int`, `float`) over strings where the value is genuinely structured
- **Atomic attributes**: break compound information into separate fields. `contact_info: str  # "name and email"` is wrong; `name: str` + `email: str` is right. This isn't just tidiness — a compound field can't be filtered or queried on individually later.

**Naming conventions**
- Entity types: `PascalCase` (`Person`, `TechCompany`)
- Edge types: `PascalCase` (`Employment`, `Partnership`)
- Attributes: `snake_case` (`start_date`, `employee_count`)
- Keep naming consistent across related types — the LLM extraction step benefits from the same conventions you'd want a human reading the schema to see

**Edge type mapping strategy**
- Prefer specific, meaningful pairs over one type per narrow role: `("Person", "Company"): ["Employment", "Investment"]` is good; `("CEO", "TechCompany"): ["CEOEmployment"]` alongside `("Engineer", "TechCompany"): ["EngineerEmployment"]` is over-fitting — you end up with a combinatorial explosion of near-identical edge types instead of one `Employment` type with a `position` attribute.
- Always keep an `("Entity", "Entity")` fallback.

## Protected attribute names

Custom entity type attributes **cannot** reuse names already used by Graphiti's core `EntityNode` class:

```
uuid, name, group_id, labels, created_at, summary, attributes, name_embedding
```

Picking one of these as a custom field name will collide with core node bookkeeping — pick a different name (e.g. `entity_name` instead of `name` if you need something name-like as a domain attribute).
