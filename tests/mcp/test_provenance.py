"""Tests for the provenance codec (mcp/provenance.py)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from knowledge_engine.mcp.provenance import (
    PROVENANCE_MARKER,
    Provenance,
    decode_provenance,
    encode_provenance,
)


def make(**overrides: object) -> Provenance:
    base: dict[str, object] = {
        "source_document_id": "doc-my-gl-001",
        "source_filename": "MY_GoLive_Spec.pdf",
        "region": "MY",
        "lifecycle_stage": "GL",
        "section_path": "4. Sensors > 4.2 Thresholds",
        "page_start": 18,
        "page_end": 19,
        "content_type": "table",
        "document_date": datetime(2025, 3, 14, tzinfo=UTC),
    }
    base.update(overrides)
    return Provenance(**base)  # type: ignore[arg-type]


def test_round_trip_is_lossless() -> None:
    provenance = make()
    assert decode_provenance(encode_provenance(provenance)) == provenance


def test_lifecycle_stage_is_normalised_and_validated() -> None:
    assert make(lifecycle_stage="agl").lifecycle_stage == "AGL"

    # DRAFT/FINAL/RELEASE/REVIEW/SOP joined GL/AGL in VALID_LIFECYCLE_STAGES so
    # real-world documents aren't rejected for using their own stage vocabulary.
    assert make(lifecycle_stage="draft").lifecycle_stage == "DRAFT"

    with pytest.raises(ValueError, match="lifecycle_stage"):
        make(lifecycle_stage="NOT_A_STAGE")


def test_citation_reads_as_a_source_reference() -> None:
    citation = make().citation()
    assert "MY_GoLive_Spec.pdf" in citation
    assert "MY/GL" in citation
    assert "pp.18-19" in citation
    assert "2025-03-14" in citation


def test_citation_uses_single_page_form_when_range_is_one_page() -> None:
    assert "p.18" in make(page_end=18).citation()
    assert "pp." not in make(page_end=18).citation()


def test_episode_name_identifies_region_stage_and_location() -> None:
    name = make().episode_name()
    assert "MY_GoLive_Spec.pdf" in name
    assert "[MY/GL]" in name
    assert "4. Sensors > 4.2 Thresholds" in name


def test_provenance_with_none_lifecycle() -> None:
    prov = make(lifecycle_stage=None)
    assert prov.lifecycle_stage is None
    assert (
        prov.citation()
        == "MY_GoLive_Spec.pdf | MY | 4. Sensors > 4.2 Thresholds | pp.18-19 | 2025-03-14"
    )
    assert prov.episode_name() == "MY_GoLive_Spec.pdf [MY] 4. Sensors > 4.2 Thresholds"


def test_provenance_with_source_context() -> None:
    prov = make(lifecycle_stage=None, source_context={"document_status": "draft"})
    assert prov.source_context == {"document_status": "draft"}
    assert prov.lifecycle_stage is None
    decoded = decode_provenance(encode_provenance(prov))
    assert decoded is not None
    assert decoded.source_context == {"document_status": "draft"}


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "This source description was typed by a human.",
        "{not valid json",
        '["a", "list"]',
        '{"region": "MY"}',  # no marker: not ours
    ],
)
def test_foreign_descriptions_decode_to_none_instead_of_raising(value: str | None) -> None:
    assert decode_provenance(value) is None


def test_unknown_schema_version_is_refused() -> None:
    # Forward compatibility: a newer writer's record must not be silently
    # misread as the current shape.
    assert decode_provenance(f'{{"{PROVENANCE_MARKER}": 999, "region": "MY"}}') is None


def test_marker_present_but_payload_invalid_decodes_to_none() -> None:
    # Right marker, wrong contents — must degrade, not raise.
    assert decode_provenance(f'{{"{PROVENANCE_MARKER}": 1, "region": "MY"}}') is None


def test_encoded_form_is_compact_json_with_the_marker() -> None:
    encoded = encode_provenance(make())
    assert encoded.startswith("{")
    assert PROVENANCE_MARKER in encoded
    assert ", " not in encoded  # compact separators
