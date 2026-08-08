"""
ingestion/metadata.py  —  DOC-10
==================================
Metadata tagging standard: defines the MetadataTag dataclass and the
logic for constructing one from the available document-level context.

Implementation plan §4 calls this "more consequential to the project's
success than any graph-theory decision" — every downstream answer to
"where did this fact come from?" depends on this being correct.

Owner: the teammate assigned to DOC-10.
Epic:  Ingestion (DOC-7 through DOC-13)

What belongs here
-----------------
MetadataTag dataclass fields (AT MINIMUM — extend as needed):
  - source_document_id : str   # stable, collision-free ID for the file
  - source_filename    : str   # human-readable original filename
  - region             : str   # e.g. "MY", "AU", "UK", "IN"
  - lifecycle_stage    : str   # "GL" or "AGL"
  - section_path       : str   # e.g. "Chapter 3 > Section 4.2"
  - page_range         : tuple[int, int]  # (start_page, end_page)
  - ingestion_timestamp: datetime
  - content_type       : str   # "paragraph" | "table" | "figure" | "heading"

Validation rules to enforce:
  - region must be drawn from a known set (from config.py KNOWN_REGIONS)
  - lifecycle_stage must be "GL" or "AGL" — hard fail on anything else
  - source_document_id must be deterministic given the same file
    (use a hash of the canonical file path + file mtime, NOT a random UUID,
     so re-ingesting the same file produces the same IDs and allows idempotent
     episode updates)

What does NOT belong here
--------------------------
- Docling parsing      → parsing/
- Segment splitting    → segmentation/
- Blurb generation     → blurbs/
- Graphiti API calls   → pipeline.py

Key references
--------------
- Implementation plan §4 (Metadata tagging)
- DOC-10 acceptance criteria
"""

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# TODO (DOC-10): Implement MetadataTag
# ---------------------------------------------------------------------------
# Replace this stub with a proper dataclass. All fields listed above should
# be present. Add Pydantic validation if the team decides to use Pydantic
# elsewhere (check with the pipeline.py owner first).
# ---------------------------------------------------------------------------


@dataclass
class MetadataTag:
    """
    Canonical metadata attached to every ingested segment.

    Carried forward into Graphiti episode properties and searchable
    on every entity/edge that was extracted from this segment.
    """

    # TODO (DOC-10): fill in typed fields per the spec above
    pass


# ---------------------------------------------------------------------------
# TODO (DOC-10): Implement build_metadata_tag()
# ---------------------------------------------------------------------------
# Factory function that takes raw inputs (file path, region string, lifecycle
# flag, a Docling element's position info) and returns a fully-populated
# MetadataTag. This is what pipeline.py calls — it should never need to know
# how IDs are generated or validated.
# ---------------------------------------------------------------------------


def build_metadata_tag() -> MetadataTag:
    """
    Construct a MetadataTag from document context.

    Args:
        # TODO (DOC-10): define the argument list
        #   - file_path: pathlib.Path  (for deterministic ID hashing)
        #   - region: str
        #   - lifecycle_stage: str     ("GL" | "AGL")
        #   - segment info from the Segment dataclass (DOC-8)

    Returns:
        A validated MetadataTag ready to attach to a BlurbedSegment.

    Raises:
        ValueError: if region or lifecycle_stage fails validation.
    """
    # TODO (DOC-10): implement
    raise NotImplementedError
