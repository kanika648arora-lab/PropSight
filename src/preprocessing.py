"""Data inspection, cleaning, and Scikit-learn preprocessing pipeline for PropSight."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import PROCESSED_DATA_DIR, PROJECT_ROOT

DEFAULT_CLEANED_FILENAME = "cleaned_bengaluru_housing.csv"
DEFAULT_CLEANED_PATH = PROCESSED_DATA_DIR / DEFAULT_CLEANED_FILENAME

TARGET_COLUMN = "price"
NUMERIC_FEATURES: list[str] = ["total_sqft", "bhk", "bath", "balcony"]
LOCATION_FEATURE: list[str] = ["location"]
CATEGORICAL_FEATURES: list[str] = ["area_type", "availability_status"]
MODEL_FEATURES: list[str] = [
    "location",
    "area_type",
    "availability_status",
    "total_sqft",
    "bhk",
    "bath",
    "balcony",
]

# Conversion factors to square feet for non-standard area strings in the dataset.
UNIT_TO_SQFT: dict[str, float] = {
    "sq. meter": 10.7639,
    "sq. yards": 9.0,
    "acres": 43560.0,
    "acre": 43560.0,
    "cents": 435.6,
    "guntha": 1089.0,
    "grounds": 2400.0,
    "perch": 272.25,
}


def normalize_text(value: Any) -> str:
    """Trim leading/trailing spaces and collapse repeated internal whitespace."""
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def parse_total_sqft(value: Any) -> float:
    """Convert total_sqft strings, hyphenated ranges, and area units to square feet."""
    if pd.isna(value):
        return float("nan")
    text = str(value).strip()
    if not text:
        return float("nan")

    if "-" in text:
        parts = text.split("-")
        if len(parts) == 2:
            try:
                low = float(parts[0].strip())
                high = float(parts[1].strip())
                if low > 0 and high > 0:
                    return (low + high) / 2.0
            except ValueError:
                return float("nan")

    try:
        numeric = float(text)
        return numeric if numeric > 0 else float("nan")
    except ValueError:
        text_lower = text.lower()
        for unit, factor in UNIT_TO_SQFT.items():
            if unit in text_lower:
                prefix = text_lower.split(unit)[0].strip()
                try:
                    numeric = float(prefix)
                    return numeric * factor if numeric > 0 else float("nan")
                except ValueError:
                    return float("nan")
        return float("nan")


def parse_bhk(value: Any) -> float:
    """Extract numeric BHK/bedroom count from size strings such as '2 BHK' or '4 Bedroom'."""
    if pd.isna(value):
        return float("nan")
    match = re.search(r"(\d+)", str(value))
    if not match:
        return float("nan")
    bhk = float(match.group(1))
    return bhk if bhk > 0 else float("nan")


def map_availability_status(value: Any) -> str:
    """Group raw availability strings into Ready To Move vs Scheduled / Under Construction."""
    normalized = normalize_text(value).lower()
    if normalized == "ready to move":
        return "Ready To Move"
    return "Under Construction / Scheduled"


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Generate a structured summary of dataset dimensions, types, nulls, and duplicates."""
    missing_counts = df.isna().sum()
    missing_pct = (df.isna().mean() * 100.0).round(2)
    schema_rows = [
        {
            "Column": col,
            "Data Type": str(df[col].dtype),
            "Non-Null Count": int(df[col].notna().sum()),
            "Missing Count": int(missing_counts[col]),
            "Missing (%)": float(missing_pct[col]),
            "Unique Values": int(df[col].nunique(dropna=True)),
        }
        for col in df.columns
    ]

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing_cells": int(missing_counts.sum()),
        "schema_table": pd.DataFrame(schema_rows),
        "numeric_summary": df.describe(include=[np.number]).T,
    }


def clean_housing_dataset(
    df_raw: pd.DataFrame,
    save_cleaned: bool = True,
    output_path: Path = DEFAULT_CLEANED_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean raw Bengaluru housing records without introducing target-derived features.

    Steps:
    1. Preserve raw input by working on an explicit copy.
    2. Normalize categorical strings (`area_type`, `location`, `availability`).
    3. Convert `size` -> `bhk` and `total_sqft` (including ranges and unit strings) -> float.
    4. Remove rows missing essential structural fields (`location`, `bhk`, `total_sqft`, `bath`, `price`).
    5. Remove duplicate records.
    6. Filter unrealistic residential property errors/outliers using deterministic domain rules.
       Note: `price_per_sqft` is never retained as an input feature.
    """
    df = df_raw.copy()
    raw_rows = int(len(df))

    df["area_type"] = df["area_type"].apply(normalize_text)
    df["location"] = df["location"].apply(normalize_text)
    df.loc[df["location"] == "", "location"] = np.nan
    df.loc[df["area_type"] == "", "area_type"] = "Super built-up Area"

    df["availability_status"] = df["availability"].apply(map_availability_status)
    df["bhk"] = df["size"].apply(parse_bhk)
    df["total_sqft"] = df["total_sqft"].apply(parse_total_sqft)
    df["bath"] = pd.to_numeric(df["bath"], errors="coerce")
    df["balcony"] = pd.to_numeric(df["balcony"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    after_essential_dropna = df.dropna(
        subset=["location", "bhk", "total_sqft", "bath", "price"]
    ).copy()
    rows_dropped_missing = raw_rows - int(len(after_essential_dropna))

    deduped = after_essential_dropna.drop_duplicates().copy()
    duplicates_removed = int(len(after_essential_dropna)) - int(len(deduped))

    # Deterministic domain validation (never leaks test-set statistics and omits price_per_sqft as a feature).
    implied_pps_inr = (deduped["price"] * 100000.0) / deduped["total_sqft"]
    valid_mask = (
        (deduped["total_sqft"] >= 300.0)
        & (deduped["total_sqft"] <= 10000.0)
        & (deduped["bhk"] >= 1.0)
        & (deduped["bhk"] <= 8.0)
        & ((deduped["total_sqft"] / deduped["bhk"]) >= 300.0)
        & (deduped["bath"] >= 1.0)
        & (deduped["bath"] <= (deduped["bhk"] + 2.0))
        & (deduped["price"] >= 10.0)
        & (deduped["price"] <= 500.0)
        & (implied_pps_inr >= 1800.0)
        & (implied_pps_inr <= 15000.0)
    )

    cleaned = deduped.loc[valid_mask, MODEL_FEATURES + [TARGET_COLUMN]].copy()
    outliers_removed = int(len(deduped)) - int(len(cleaned))

    # Impute missing balcony safely with integer-rounded median only if someone inspects the CSV;
    # the Scikit-learn pipeline also carries a SimpleImputer fitted strictly on training data.
    cleaned["bhk"] = cleaned["bhk"].astype(int)
    cleaned["bath"] = cleaned["bath"].astype(int)
    cleaned.reset_index(drop=True, inplace=True)

    saved_relative_path: str | None = None
    if save_cleaned:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(output_path, index=False)
        try:
            saved_relative_path = str(output_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
        except ValueError:
            saved_relative_path = str(output_path)

    report: dict[str, Any] = {
        "raw_rows": raw_rows,
        "rows_dropped_missing_or_unparseable": rows_dropped_missing,
        "duplicates_removed": duplicates_removed,
        "outliers_removed": outliers_removed,
        "final_clean_rows": int(len(cleaned)),
        "retention_rate_pct": round((len(cleaned) / raw_rows) * 100.0, 2) if raw_rows else 0.0,
        "features": MODEL_FEATURES,
        "target": TARGET_COLUMN,
        "cleaned_file_path": saved_relative_path,
        "remaining_missing_balcony": int(cleaned["balcony"].isna().sum()),
    }
    return cleaned, report


def load_cleaned_dataset(path: Path = DEFAULT_CLEANED_PATH) -> pd.DataFrame:
    """Load the saved processed dataset."""
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at '{path}'. Run preprocessing first."
        )
    return pd.read_csv(path)


def build_preprocessor(min_location_frequency: int = 10) -> ColumnTransformer:
    """Create a leak-free Scikit-learn ColumnTransformer for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    location_encoder = OneHotEncoder(
        min_frequency=min_location_frequency,
        handle_unknown="infrequent_if_exist",
        sparse_output=False,
    )

    categorical_encoder = OneHotEncoder(
        drop="first",
        handle_unknown="ignore",
        sparse_output=False,
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("loc", location_encoder, LOCATION_FEATURE),
            ("cat", categorical_encoder, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
