import datetime
import hashlib
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from knowledge_engine.ingestion.metadata import GraphitiMetadata

# Allowed document formats for intake
ALLOWED_EXTENSIONS = {
    ".pdf",
    ".csv",
    ".json",
    ".txt",
    ".md",
    ".docx",
    ".xlsx",
    ".pptx",
    ".html",
    ".parquet",
    ".png",
    ".jpg",
    ".jpeg",
}

# Known regions fallback set
DEFAULT_KNOWN_REGIONS = {
    "AU",
    "UK",
    "MY",
    "IN",
    "US",
    "EU",
    "NA",
    "OC",
    "GLOBAL",
    "NORTH_AMERICA",
    "EUROPE",
    "OCEANIA",
    "AUSTRALIA",
}

# Lifecycle stage hints mapping
LIFECYCLE_STAGE_MAP = {
    "GL": "GL",
    "AGL": "AGL",
    "DRAFT": "DRAFT",
    "FINAL": "FINAL",
    "RELEASE": "RELEASE",
    "REVIEW": "REVIEW",
    "SOP": "SOP",
}

REGION_ALIAS_MAP = {
    "NORTH AMERICA": "NORTH_AMERICA",
    "NORTH_AMERICA": "NORTH_AMERICA",
    "AUSTRALIA": "AUSTRALIA",
    "EUROPE": "EUROPE",
    "OCEANIA": "OCEANIA",
    "GLOBAL": "GLOBAL",
}


def get_known_regions() -> set[str]:
    """Retrieve known region codes dynamically from config if available."""
    try:
        from knowledge_engine.config import get_settings

        settings = get_settings()
        if hasattr(settings, "known_regions") and settings.known_regions:
            return {r.strip().upper() for r in settings.known_regions}
    except Exception:
        pass
    return DEFAULT_KNOWN_REGIONS


def validate_filename(filename: str) -> None:
    """
    Validates that the file has a supported format extension and is not hidden.
    """
    if filename.startswith("."):
        raise ValueError(f"Hidden file '{filename}' is ignored.")

    ext = Path(filename).suffix.lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{ext}' in file '{filename}'. "
            f"Allowed extensions: {sorted(list(ALLOWED_EXTENSIONS))}"
        )


def infer_metadata_from_path(file_path: Path, intake_path: Path) -> dict[str, Any]:
    """
    Infers metadata (region, lifecycle_stage, vendor, doc_type, year) from
    folder hierarchy and filename if present.
    """
    known_regions = get_known_regions()

    inferred_region: str | None = None
    inferred_stage: str | None = None
    extra: dict[str, Any] = {}

    try:
        rel_path = file_path.relative_to(intake_path)
        parts = [p.strip() for p in rel_path.parts[:-1]]  # directory parts
    except ValueError:
        parts = []

    # Check path components for region / stage hints
    for part in parts:
        part_upper = part.upper()

        # Region check
        if part_upper in known_regions or part_upper in REGION_ALIAS_MAP:
            inferred_region = REGION_ALIAS_MAP.get(part_upper, part_upper)
            continue

        # Lifecycle stage check
        if part_upper in LIFECYCLE_STAGE_MAP:
            inferred_stage = LIFECYCLE_STAGE_MAP[part_upper]
            continue

        # Department / category hints (e.g. annual reports, product_specs_manuals, release_notes)
        if "vendor" not in extra and len(part) > 1 and not part.isdigit():
            extra["category"] = part

    # Check filename for region / stage hints if not found in path
    filename_upper = file_path.stem.upper()
    for reg in known_regions:
        if reg in filename_upper and not inferred_region:
            inferred_region = reg
            break

    for stage_key in LIFECYCLE_STAGE_MAP:
        if stage_key in filename_upper and not inferred_stage:
            inferred_stage = LIFECYCLE_STAGE_MAP[stage_key]
            break

    # Extract year if present in filename or path (e.g. 2024, 2025)
    year_match = re.search(r"\b(19\d\d|20\d\d)\b", str(file_path))
    if year_match:
        extra["year"] = year_match.group(1)

    return {
        "region": inferred_region or "GLOBAL",
        "lifecycle_stage": inferred_stage,
        "extra": extra,
    }


class ManifestEntry(BaseModel):
    source_path: str = Field(..., description="String or Path to the file.")
    region: str = Field("GLOBAL", description="Region code or partition.")
    lifecycle_stage: str | None = Field(None, description="Lifecycle stage or version tag.")
    source_context: dict[str, str] | None = Field(
        None, description="Extensible source metadata tags."
    )
    file_hash: str = Field(..., description="SHA-256 hash string for integrity tracking.")
    timestamp: str = Field(..., description="ISO timestamp of intake.")
    extra: dict[str, Any] = Field(
        default_factory=dict, description="Additional inferred enterprise tags."
    )

    def to_metadata(self) -> GraphitiMetadata:
        """
        Maps the manifest entry to GraphitiMetadata.
        """
        return GraphitiMetadata(
            group_id=self.region,
            lifecycle_stage=self.lifecycle_stage,
            source_context=self.source_context,
            source_path=self.source_path,
            file_hash=self.file_hash,
            timestamp=self.timestamp,
        )


def calculate_sha256(file_path: Path) -> str:
    """
    Calculates SHA-256 hash of a file.
    """
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            sha256.update(chunk)
    return sha256.hexdigest()


def scan_and_generate_manifest(
    intake_dir: str | Path,
    max_file_size_mb: float = 50.0,
) -> list[ManifestEntry]:
    """
    Scans the intake directory recursively for any supported documents.

    Generates and returns a list of ManifestEntry objects with inferred or default
    metadata tags. Supports flat folders, 1-level, 2-level, and deep directory trees.
    Files larger than max_file_size_mb (default 50MB) are safely skipped to avoid OOM.
    """
    intake_path = Path(intake_dir).resolve()
    if not intake_path.exists():
        raise FileNotFoundError(f"Intake directory does not exist: {intake_dir}")

    entries: list[ManifestEntry] = []

    # Handle single file passed as intake_dir
    if intake_path.is_file():
        file_paths = [intake_path]
        base_dir = intake_path.parent
    else:
        file_paths = sorted([p for p in intake_path.rglob("*") if p.is_file()])
        base_dir = intake_path

    timestamp = datetime.datetime.now(datetime.UTC).isoformat()

    for file_path in file_paths:
        # Ignore hidden files, DS_Store, etc.
        if file_path.name.startswith("."):
            continue

        # File size safety guard to prevent RAM exhaustion (OOM)
        file_size_mb = file_path.stat().st_size / (1024 * 1024)
        if file_size_mb > max_file_size_mb:
            print(
                f"[Manifest] Skipping oversized file '{file_path.name}' ({file_size_mb:.1f} MB exceeds safety threshold of {max_file_size_mb} MB).",
                flush=True,
            )
            continue

        try:
            validate_filename(file_path.name)
        except ValueError:
            # Skip unsupported formats silently
            continue

        file_hash = calculate_sha256(file_path)
        inferred = infer_metadata_from_path(file_path, base_dir)

        entry = ManifestEntry(
            source_path=str(file_path.resolve()).replace("\\", "/"),
            region=inferred["region"],
            lifecycle_stage=inferred["lifecycle_stage"],
            source_context=None,
            file_hash=file_hash,
            timestamp=timestamp,
            extra=inferred["extra"],
        )
        entries.append(entry)

    return entries
