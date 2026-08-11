from dataclasses import dataclass
from datetime import datetime

from graphiti_core.nodes import EpisodeType

from knowledge_engine.graph.mapper import build_episode_kwargs, parse_edge_attributes


@dataclass
class FakeSegment:
    segment_id: str
    section_path: str
    page_range: tuple[int, int]
    content_type: str


@dataclass
class FakeMetadata:
    source_document_id: str
    source_filename: str
    region: str
    lifecycle_stage: str
    section_path: str
    page_range: tuple[int, int]
    content_type: str


def test_build_episode_kwargs_maps_metadata_to_graphiti_episode() -> None:
    segment = FakeSegment("s1", "Fallback Section", (1, 1), "paragraph")
    metadata = FakeMetadata(
        source_document_id="DOC-SENSOR-AU-2024-GL",
        source_filename="au_gl.md",
        region="AU",
        lifecycle_stage="GL",
        section_path="Chapter 4 > Section 4.2",
        page_range=(12, 13),
        content_type="paragraph",
    )
    reference_time = datetime(2024, 3, 1)

    kwargs = build_episode_kwargs(segment, metadata, "context\n\nbody", reference_time)

    assert kwargs["name"] == "DOC-SENSOR-AU-2024-GL:s1"
    assert kwargs["episode_body"] == "context\n\nbody"
    assert kwargs["source"] is EpisodeType.text
    assert kwargs["reference_time"] is reference_time
    assert kwargs["group_id"] == "AU"
    assert "au_gl.md" in kwargs["source_description"]
    assert "region=AU" in kwargs["source_description"]
    assert "lifecycle=GL" in kwargs["source_description"]
    assert "Chapter 4 > Section 4.2" in kwargs["source_description"]
    assert "pages 12-13" in kwargs["source_description"]
    assert kwargs["entity_types"]
    assert kwargs["edge_types"]
    assert kwargs["edge_type_map"][("Entity", "Entity")] == ["RelatedTo"]
    assert "provenance" in kwargs["custom_extraction_instructions"]


def test_parse_edge_attributes_from_dict_and_object() -> None:
    dict_edge = {
        "attributes": {
            "source_document_id": "DOC-123",
            "lifecycle_stage": "GL",
            "page_range": [1, 5],
        }
    }
    parsed = parse_edge_attributes(dict_edge)
    assert parsed == {
        "source_document_id": "DOC-123",
        "lifecycle_stage": "GL",
        "page_range": [1, 5],
    }

    class FakeEdge:
        attributes = {
            "source_document_id": "DOC-456",
            "lifecycle_stage": "AGL",
            "page_range": (10, 12),
        }

    parsed_obj = parse_edge_attributes(FakeEdge())
    assert parsed_obj == {
        "source_document_id": "DOC-456",
        "lifecycle_stage": "AGL",
        "page_range": (10, 12),
    }

    parsed_empty = parse_edge_attributes({})
    assert parsed_empty == {
        "source_document_id": "unknown-document",
        "lifecycle_stage": "unknown",
        "page_range": None,
    }

