"""Map structured ingestion output into Graphiti episode kwargs."""

from datetime import datetime
from typing import Any

from graphiti_core.nodes import EpisodeType

from knowledge_engine.graph.schema import get_edge_type_map, get_edge_types, get_entity_types

CUSTOM_EXTRACTION_INSTRUCTIONS = """
Extract a domain-agnostic enterprise documentation graph. Prefer the supplied entity
and edge types, keep lifecycle stage such as GL/AGL as properties, and keep region as
provenance/partition metadata rather than an entity type. Preserve source document
IDs, filenames, section/page evidence, lifecycle stage, and disputed/supersession
signals whenever the text supports them. Use RelatedTo only for real relationships
that do not fit the more specific vocabulary.
""".strip()


def _get_value(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _format_page_range(page_range: Any) -> str:
    if page_range is None:
        return "unknown pages"
    if isinstance(page_range, tuple | list) and len(page_range) == 2:
        return f"pages {page_range[0]}-{page_range[1]}"
    return f"pages {page_range}"


def parse_edge_attributes(edge: Any) -> dict[str, Any]:
    """Parse edge.attributes into a standard dict containing core metadata fields.

    Parameters
    ----------
    edge : Any
        An EntityEdge instance or dictionary.

    Returns
    -------
    dict[str, Any]
        Dictionary with keys: source_document_id, lifecycle_stage, page_range.
    """
    if isinstance(edge, dict):
        attrs = edge.get("attributes", {})
    else:
        attrs = getattr(edge, "attributes", {})

    if not isinstance(attrs, dict):
        attrs = {}

    return {
        "source_document_id": attrs.get("source_document_id", "unknown-document"),
        "lifecycle_stage": attrs.get("lifecycle_stage"),
        "page_range": attrs.get("page_range"),
    }


def build_episode_kwargs(
    segment: Any,
    metadata: Any,
    body: str,
    reference_time: datetime,
) -> dict[str, Any]:
    """Build keyword arguments for ``Graphiti.add_episode`` from one segment."""
    source_document_id = _get_value(metadata, "source_document_id", "unknown-document")
    source_filename = _get_value(metadata, "source_filename", "unknown-source")
    region = _get_value(metadata, "region", "unknown")
    lifecycle_stage = _get_value(metadata, "lifecycle_stage", None)
    section_path = _get_value(
        metadata, "section_path", _get_value(segment, "section_path", "unknown section")
    )
    page_range = _get_value(metadata, "page_range", _get_value(segment, "page_range", None))
    content_type = _get_value(metadata, "content_type", _get_value(segment, "content_type", "text"))
    segment_id = _get_value(segment, "segment_id", _get_value(segment, "id", "segment"))

    lifecycle_str = (
        f" | lifecycle={lifecycle_stage}"
        if lifecycle_stage and lifecycle_stage != "unknown"
        else ""
    )

    return {
        "name": f"{source_document_id}:{segment_id}",
        "episode_body": body,
        "source": EpisodeType.text,
        "source_description": (
            f"{source_filename} | region={region}{lifecycle_str} | "
            f"section={section_path} | {_format_page_range(page_range)} | type={content_type}"
        ),
        "reference_time": reference_time,
        "group_id": str(region),
        "entity_types": get_entity_types(),
        "edge_types": get_edge_types(),
        "edge_type_map": get_edge_type_map(),
        "custom_extraction_instructions": CUSTOM_EXTRACTION_INSTRUCTIONS,
    }
