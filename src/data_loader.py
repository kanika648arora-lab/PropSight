"""Dataset acquisition, validation, and loading utilities for PropSight."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "dataset" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "dataset" / "processed"
CUSTOM_DATA_DIR = PROJECT_ROOT / "dataset" / "custom"

DEFAULT_RAW_FILENAME = "Bengaluru_House_Data.csv"
DEFAULT_RAW_PATH = RAW_DATA_DIR / DEFAULT_RAW_FILENAME
DATASET_METADATA_PATH = RAW_DATA_DIR / "dataset_metadata.json"

DATASET_NAME = "Bengaluru House Price Dataset"
KAGGLE_DATASET_PAGE = "https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data"
KAGGLE_DIRECT_DOWNLOAD_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/amitabhajoy/bengaluru-house-price-data"
)
ALTERNATIVE_CSV_URL = (
    "https://raw.githubusercontent.com/dphi-official/Datasets/master/Bengaluru_House_Data.csv"
)
DATASET_LICENSE = "CC0: Public Domain (Kaggle: amitabhajoy/bengaluru-house-price-data)"

EXPECTED_COLUMNS: list[str] = [
    "area_type",
    "availability",
    "location",
    "size",
    "society",
    "total_sqft",
    "bath",
    "balcony",
    "price",
]

CORE_MODEL_COLUMNS: list[str] = [
    "area_type",
    "location",
    "size",
    "total_sqft",
    "bath",
    "price",
]


@dataclass
class ValidationResult:
    """Result of validating a raw housing CSV dataset."""

    is_valid: bool
    errors: list[str]
    warnings: list[str]
    row_count: int
    column_count: int
    columns: list[str]


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a local file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_housing_dataframe(
    df: pd.DataFrame,
    require_all_raw_columns: bool = True,
    min_rows: int = 50,
) -> ValidationResult:
    """Validate that a DataFrame conforms to the Bengaluru housing schema and types."""
    errors: list[str] = []
    warnings: list[str] = []

    if df.empty:
        errors.append("The dataset is empty (0 rows).")
        return ValidationResult(
            is_valid=False,
            errors=errors,
            warnings=warnings,
            row_count=0,
            column_count=len(df.columns),
            columns=list(df.columns),
        )

    columns = [str(col).strip() for col in df.columns]
    required = EXPECTED_COLUMNS if require_all_raw_columns else CORE_MODEL_COLUMNS
    missing_cols = [col for col in required if col not in columns]
    if missing_cols:
        errors.append(
            f"Missing required column(s): {', '.join(missing_cols)}."
        )

    if len(df) < min_rows:
        errors.append(
            f"Dataset has only {len(df)} rows; at least {min_rows} rows are required for reliable training."
        )

    # Check data types / parseability of key columns when present.
    if "price" in df.columns:
        price_num = pd.to_numeric(df["price"], errors="coerce")
        valid_price_ratio = float(price_num.notna().mean())
        if valid_price_ratio < 0.8:
            errors.append(
                f"Column 'price' must be numeric (only {valid_price_ratio:.1%} valid numeric values)."
            )
        elif (price_num.dropna() <= 0).mean() > 0.1:
            errors.append("Column 'price' contains too many non-positive values.")

    if "bath" in df.columns:
        bath_num = pd.to_numeric(df["bath"], errors="coerce")
        if float(bath_num.notna().mean()) < 0.7:
            errors.append("Column 'bath' must contain predominantly numeric values.")

    if "balcony" in df.columns:
        balcony_num = pd.to_numeric(df["balcony"], errors="coerce")
        if float(balcony_num.notna().mean()) < 0.5:
            warnings.append("Column 'balcony' has many non-numeric or missing entries.")

    if "total_sqft" in df.columns:
        non_null_sqft = df["total_sqft"].dropna().astype(str).str.strip()
        if non_null_sqft.empty:
            errors.append("Column 'total_sqft' has no non-null values.")

    if "location" in df.columns:
        non_null_loc = df["location"].dropna().astype(str).str.strip()
        if non_null_loc.nunique() < 2:
            warnings.append("Column 'location' has fewer than 2 distinct values.")

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        columns=columns,
    )


def _extract_csv_bytes_from_response(content: bytes, content_type: str) -> bytes:
    """Extract CSV bytes from direct CSV or ZIP responses."""
    is_zip = "zip" in content_type.lower() or content[:4] == b"PK\x03\x04"
    if not is_zip:
        return content

    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        csv_members = [name for name in zf.namelist() if name.lower().endswith(".csv")]
        if not csv_members:
            raise ValueError("Downloaded ZIP archive does not contain a CSV file.")
        return zf.read(csv_members[0])


def _try_download_csv(url: str, timeout_seconds: int = 25) -> bytes:
    """Attempt to download a CSV (or ZIP wrapping a CSV) from a public URL."""
    headers = {"User-Agent": "PropSight-DatasetLoader/1.0"}
    response = requests.get(url, headers=headers, timeout=timeout_seconds)
    response.raise_for_status()
    content_type = response.headers.get("Content-Type", "")
    if "text/html" in content_type.lower():
        raise ValueError(f"URL returned HTML instead of CSV data: {url}")
    return _extract_csv_bytes_from_response(response.content, content_type)


def save_dataset_metadata(
    csv_path: Path,
    source_url: str,
    df: pd.DataFrame,
    notes: str = "",
) -> dict[str, Any]:
    """Persist provenance and schema metadata alongside the raw CSV."""
    metadata: dict[str, Any] = {
        "dataset_name": DATASET_NAME,
        "preferred_kaggle_page": KAGGLE_DATASET_PAGE,
        "source_url": source_url,
        "license": DATASET_LICENSE,
        "download_date_utc": datetime.now(timezone.utc).isoformat(),
        "file_path": str(csv_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": list(df.columns),
        "sha256": compute_sha256(csv_path),
        "historical_scope_note": (
            "Historical Bengaluru residential property listings (price in INR Lakhs); "
            "not live property-market pricing."
        ),
    }
    if notes:
        metadata["acquisition_notes"] = notes

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def acquire_dataset(
    force_download: bool = False,
    target_path: Path = DEFAULT_RAW_PATH,
) -> tuple[Path, dict[str, Any]]:
    """Acquire and validate the genuine Bengaluru House Price Dataset.

    Tries Kaggle first, then falls back to the public GitHub CSV mirror.
    Raises RuntimeError without generating synthetic data if both sources fail.
    """
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if target_path.exists() and not force_download:
        df_existing = pd.read_csv(target_path)
        validation = validate_housing_dataframe(df_existing)
        if validation.is_valid:
            if DATASET_METADATA_PATH.exists():
                meta = json.loads(DATASET_METADATA_PATH.read_text(encoding="utf-8"))
            else:
                meta = save_dataset_metadata(
                    target_path,
                    source_url=KAGGLE_DATASET_PAGE,
                    df=df_existing,
                    notes="Validated existing local raw CSV.",
                )
            return target_path, meta

    attempts: list[tuple[str, str]] = [
        ("Kaggle Direct API", KAGGLE_DIRECT_DOWNLOAD_URL),
        ("GitHub Public CSV Mirror", ALTERNATIVE_CSV_URL),
    ]
    errors: list[str] = []

    for label, url in attempts:
        try:
            raw_bytes = _try_download_csv(url)
            df = pd.read_csv(io.BytesIO(raw_bytes))
            validation = validate_housing_dataframe(df)
            if not validation.is_valid:
                errors.append(f"{label} ({url}): Validation failed: {'; '.join(validation.errors)}")
                continue

            target_path.write_bytes(raw_bytes)
            note = (
                "Downloaded directly from Kaggle."
                if label.startswith("Kaggle")
                else f"Kaggle direct download unavailable; acquired from verified public mirror ({label})."
            )
            metadata = save_dataset_metadata(
                target_path,
                source_url=url,
                df=df,
                notes=note,
            )
            return target_path, metadata
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{label} ({url}): {exc}")

    raise RuntimeError(
        "Unable to download the genuine housing dataset from any public source. "
        "No synthetic dataset was created. Please place Bengaluru_House_Data.csv "
        f"manually in '{target_path}'. Attempt details:\n- " + "\n- ".join(errors)
    )


def load_raw_dataset(path: Path | None = None) -> pd.DataFrame:
    """Load the raw housing CSV without modifying it."""
    target = path or DEFAULT_RAW_PATH
    if not target.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at '{target}'. Run dataset acquisition or upload a valid CSV."
        )
    df = pd.read_csv(target)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def load_dataset_metadata() -> dict[str, Any] | None:
    """Return stored raw dataset metadata if available."""
    if not DATASET_METADATA_PATH.exists():
        return None
    try:
        return json.loads(DATASET_METADATA_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def list_available_datasets() -> list[Path]:
    """Return validated CSV dataset files available in raw and custom directories."""
    candidates: list[Path] = []
    for folder in (RAW_DATA_DIR, CUSTOM_DATA_DIR):
        if folder.exists():
            candidates.extend(sorted(folder.glob("*.csv")))
    return candidates


def save_validated_custom_dataset(uploaded_bytes: bytes, filename: str) -> tuple[Path | None, ValidationResult]:
    """Validate an uploaded CSV before saving it to dataset/custom/; never overwrites raw data."""
    safe_name = Path(filename).name
    if not safe_name.lower().endswith(".csv"):
        safe_name = f"{safe_name}.csv"

    try:
        df = pd.read_csv(io.BytesIO(uploaded_bytes))
    except Exception as exc:  # noqa: BLE001
        return None, ValidationResult(
            is_valid=False,
            errors=[f"Unable to parse CSV file: {exc}"],
            warnings=[],
            row_count=0,
            column_count=0,
            columns=[],
        )

    df.columns = [str(c).strip() for c in df.columns]
    validation = validate_housing_dataframe(df, require_all_raw_columns=True)
    if not validation.is_valid:
        return None, validation

    CUSTOM_DATA_DIR.mkdir(parents=True, exist_ok=True)
    dest_path = CUSTOM_DATA_DIR / safe_name
    dest_path.write_bytes(uploaded_bytes)
    return dest_path, validation


if __name__ == "__main__":
    csv_path, meta = acquire_dataset()
    print(f"Dataset ready at: {csv_path}")
    print(json.dumps(meta, indent=2))
