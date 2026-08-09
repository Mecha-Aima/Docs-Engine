import hashlib
import datetime
import re
from pathlib import Path
from typing import List, Literal, Union
from pydantic import BaseModel, Field, field_validator
from src.knowledge_engine.ingestion.metadata import GraphitiMetadata

VALID_REGIONS = {"US", "UK", "MY", "AU"}
VALID_STAGES = {"GL", "AGL"}

# Allowed document formats for intake
ALLOWED_EXTENSIONS = {".pdf", ".csv", ".json", ".txt", ".md", ".docx", ".parquet"}

# Naming convention: Alpha-numeric, hyphens, underscores, no spaces or invalid characters
FILENAME_REGEX = re.compile(r"^[a-zA-Z0-9_-]+\.[a-zA-Z0-9]+$")


def validate_filename(filename: str) -> None:
    """
    Validates that the file name meets intake naming standards:
    1. Valid file extension.
    2. Contains no spaces or special characters (only alphanumeric, '_', '-').
    """
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{ext}' in file '{filename}'. "
            f"Allowed extensions: {sorted(list(ALLOWED_EXTENSIONS))}"
        )

    if not FILENAME_REGEX.match(filename):
        raise ValueError(
            f"Invalid file naming convention for '{filename}'. "
            f"Filenames must only use alphanumeric characters, underscores, or hyphens (no spaces)."
        )


class ManifestEntry(BaseModel):
    source_path: str = Field(..., description="String or Path to the file.")
    region: str = Field(..., description="Region code (e.g., US, UK, MY, AU).")
    lifecycle_stage: Literal["GL", "AGL"] = Field(..., description="Lifecycle stage of the document.")
    file_hash: str = Field(..., description="SHA-256 hash string for integrity tracking.")
    timestamp: str = Field(..., description="ISO timestamp of intake.")

    @field_validator("region")
    @classmethod
    def validate_region(cls, v: str) -> str:
        upper_v = v.upper()
        if upper_v not in VALID_REGIONS:
            raise ValueError(f"Invalid region '{v}'. Allowed regions are: {sorted(list(VALID_REGIONS))}")
        return upper_v

    def to_metadata(self) -> GraphitiMetadata:
        """
        Maps the manifest entry to GraphitiMetadata.
        """
        return GraphitiMetadata(
            group_id=self.region,
            lifecycle_stage=self.lifecycle_stage,
            source_path=self.source_path,
            file_hash=self.file_hash,
            timestamp=self.timestamp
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


def scan_and_generate_manifest(intake_dir: Union[str, Path]) -> List[ManifestEntry]:
    """
    Scans the intake directory following the folder landing convention:
    {intake_dir}/{region}/{lifecycle_stage}/filename
    
    Generates and returns a list of ManifestEntry objects.
    """
    intake_path = Path(intake_dir)
    if not intake_path.exists():
        raise FileNotFoundError(f"Intake directory does not exist: {intake_dir}")

    entries: List[ManifestEntry] = []

    # Iterate recursively through all files
    for file_path in intake_path.rglob("*"):
        if not file_path.is_file():
            continue

        # Get relative path to intake_dir
        try:
            rel_path = file_path.relative_to(intake_path)
        except ValueError:
            continue

        # Expecting path parts: region / stage / filename
        parts = rel_path.parts
        if len(parts) < 3:
            # Not matching the expected structure depth
            continue

        # Region is the first part, lifecycle_stage is the second part
        region = parts[0].upper()
        lifecycle_stage = parts[1].upper()

        if region not in VALID_REGIONS or lifecycle_stage not in VALID_STAGES:
            raise ValueError(
                f"Invalid directory organization for file {rel_path}. "
                f"Region '{region}' must be one of {VALID_REGIONS} and "
                f"lifecycle stage '{lifecycle_stage}' must be one of {VALID_STAGES}."
            )

        # Enforce file naming convention
        validate_filename(file_path.name)

        file_hash = calculate_sha256(file_path)
        timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()

        entry = ManifestEntry(
            source_path=str(file_path.resolve()).replace("\\", "/"),
            region=region,
            lifecycle_stage=lifecycle_stage,
            file_hash=file_hash,
            timestamp=timestamp
        )
        entries.append(entry)

    return entries