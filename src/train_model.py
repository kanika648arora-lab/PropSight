"""Model training, validation, and atomic persistence for PropSight."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data_loader import DEFAULT_RAW_PATH, PROJECT_ROOT, load_raw_dataset, validate_housing_dataframe
from src.evaluation import compute_regression_metrics, extract_feature_coefficients
from src.preprocessing import (
    DEFAULT_CLEANED_PATH,
    MODEL_FEATURES,
    TARGET_COLUMN,
    build_preprocessor,
    clean_housing_dataset,
)

MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "house_price_model.pkl"
DEFAULT_METRICS_PATH = MODELS_DIR / "model_metrics.json"
DEFAULT_METADATA_PATH = MODELS_DIR / "model_metadata.json"
DEFAULT_EVAL_DATA_PATH = MODELS_DIR / "test_evaluation_data.csv"
DEFAULT_COEF_PATH = MODELS_DIR / "feature_coefficients.csv"


def _atomic_write_text(target_path: Path, text: str) -> None:
    """Write text via a temporary sibling file and atomically replace target."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, target_path)


def _atomic_write_csv(target_path: Path, df: pd.DataFrame) -> None:
    """Write DataFrame to CSV atomically via a temporary sibling file."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, target_path)


def _atomic_write_joblib(target_path: Path, obj: Any) -> None:
    """Persist joblib object atomically via a temporary sibling file."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    joblib.dump(obj, tmp_path)
    os.replace(tmp_path, target_path)


def _extract_frequent_locations(pipeline: Pipeline, df_clean: pd.DataFrame) -> list[str]:
    """Extract sorted frequent locations retained by OneHotEncoder in the fitted pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    loc_encoder = preprocessor.named_transformers_["loc"]
    categories = list(loc_encoder.categories_[0])
    infrequent_mask = getattr(loc_encoder, "infrequent_categories_", [None])[0]
    infrequent_set = set(infrequent_mask) if infrequent_mask is not None else set()

    frequent = [str(loc) for loc in categories if loc not in infrequent_set]
    if not frequent:
        frequent = sorted(df_clean["location"].dropna().unique().tolist())
    return sorted(frequent)


def train_and_save_model(
    raw_dataset_path: Path | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
    min_location_frequency: int = 10,
    progress_callback: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Train Linear Regression end-to-end with safe validation before artifact replacement.

    If any validation, cleaning, training, or metric check fails, existing model artifacts
    on disk remain untouched.
    """

    def report_progress(pct: int, msg: str) -> None:
        if progress_callback is not None:
            progress_callback(pct, msg)

    dataset_path = raw_dataset_path or DEFAULT_RAW_PATH
    report_progress(10, "Loading and validating raw housing dataset...")
    df_raw = load_raw_dataset(dataset_path)
    validation = validate_housing_dataframe(df_raw, require_all_raw_columns=True)
    if not validation.is_valid:
        raise ValueError("Dataset validation failed: " + "; ".join(validation.errors))

    report_progress(30, "Cleaning records and preparing features without target leakage...")
    df_clean, cleaning_report = clean_housing_dataset(
        df_raw,
        save_cleaned=True,
        output_path=DEFAULT_CLEANED_PATH,
    )
    if len(df_clean) < 100:
        raise ValueError(
            f"Too few valid records remaining after cleaning ({len(df_clean)}); cannot train model safely."
        )

    X = df_clean[MODEL_FEATURES].copy()
    y = df_clean[TARGET_COLUMN].copy()

    report_progress(45, "Splitting dataset into 80% training and 20% unseen test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    report_progress(65, "Fitting Scikit-learn preprocessing pipeline and LinearRegression()...")
    preprocessor = build_preprocessor(min_location_frequency=min_location_frequency)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )
    pipeline.fit(X_train, y_train)

    report_progress(80, "Evaluating model performance on unseen test data...")
    y_pred = pipeline.predict(X_test)
    if not np.all(np.isfinite(y_pred)):
        raise RuntimeError("Model generated non-finite predictions during test evaluation.")

    metrics = compute_regression_metrics(y_test, y_pred)
    if not all(np.isfinite(val) for val in metrics.values()):
        raise RuntimeError("Evaluation metrics contain non-finite values.")

    # Verify a realistic sample prediction works with the fitted pipeline before replacing disk model.
    sample_row = X_train.iloc[[0]].copy()
    sample_pred = pipeline.predict(sample_row)
    if not np.all(np.isfinite(sample_pred)):
        raise RuntimeError("Sample validation prediction failed.")

    residuals = np.asarray(y_test, dtype=float) - np.asarray(y_pred, dtype=float)
    eval_df = pd.DataFrame(
        {
            "actual_price": np.asarray(y_test, dtype=float),
            "predicted_price": np.asarray(y_pred, dtype=float),
            "residual": residuals,
        }
    )

    coef_df = extract_feature_coefficients(pipeline)
    frequent_locations = _extract_frequent_locations(pipeline, df_clean)
    area_types = sorted(df_clean["area_type"].dropna().unique().tolist())
    availability_statuses = sorted(df_clean["availability_status"].dropna().unique().tolist())

    trained_at = datetime.now(timezone.utc).isoformat()
    try:
        rel_source = str(dataset_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        rel_source = str(dataset_path)

    metrics_payload: dict[str, Any] = {
        "r2_score": round(metrics["r2_score"], 6),
        "mae": round(metrics["mae"], 4),
        "mse": round(metrics["mse"], 4),
        "rmse": round(metrics["rmse"], 4),
        "target_unit": "INR Lakhs",
        "test_record_count": int(len(X_test)),
        "residual_mean": round(float(residuals.mean()), 4),
        "residual_std": round(float(residuals.std()), 4),
        "evaluated_at_utc": trained_at,
    }

    metadata_payload: dict[str, Any] = {
        "project": "PropSight",
        "algorithm": "Linear Regression (sklearn.linear_model.LinearRegression)",
        "model_status": "Trained & Ready",
        "trained_at_utc": trained_at,
        "dataset_source": rel_source,
        "cleaned_dataset_path": cleaning_report.get("cleaned_file_path"),
        "total_raw_records": int(cleaning_report["raw_rows"]),
        "total_clean_records": int(len(df_clean)),
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "test_size_ratio": test_size,
        "random_state": random_state,
        "min_location_frequency": min_location_frequency,
        "features_used": MODEL_FEATURES,
        "target_variable": TARGET_COLUMN,
        "target_unit": "INR Lakhs",
        "intercept_lakhs": round(float(pipeline.named_steps["regressor"].intercept_), 4),
        "encoded_feature_count": int(len(coef_df)),
        "frequent_locations_count": int(len(frequent_locations)),
        "frequent_locations": frequent_locations,
        "area_types": area_types,
        "availability_statuses": availability_statuses,
        "feature_bounds": {
            "total_sqft_min": float(df_clean["total_sqft"].min()),
            "total_sqft_max": float(df_clean["total_sqft"].max()),
            "bhk_min": int(df_clean["bhk"].min()),
            "bhk_max": int(df_clean["bhk"].max()),
            "bath_min": int(df_clean["bath"].min()),
            "bath_max": int(df_clean["bath"].max()),
            "balcony_min": 0,
            "balcony_max": int(np.nanmax(df_clean["balcony"].fillna(3))),
        },
        "cleaning_summary": cleaning_report,
    }

    report_progress(92, "Safely saving validated model artifacts and metadata...")
    _atomic_write_joblib(DEFAULT_MODEL_PATH, pipeline)
    _atomic_write_text(DEFAULT_METRICS_PATH, json.dumps(metrics_payload, indent=2))
    _atomic_write_text(DEFAULT_METADATA_PATH, json.dumps(metadata_payload, indent=2))
    _atomic_write_csv(DEFAULT_EVAL_DATA_PATH, eval_df)
    _atomic_write_csv(DEFAULT_COEF_PATH, coef_df)

    report_progress(100, "Model training and validation completed successfully.")
    return {
        "pipeline": pipeline,
        "metrics": metrics_payload,
        "metadata": metadata_payload,
        "evaluation_data": eval_df,
        "coefficients": coef_df,
    }


if __name__ == "__main__":
    result = train_and_save_model()
    print("Training completed successfully!")
    print("Metrics:", json.dumps(result["metrics"], indent=2))
    print(
        f"Train records: {result['metadata']['train_records']}, "
        f"Test records: {result['metadata']['test_records']}, "
        f"Encoded features: {result['metadata']['encoded_feature_count']}"
    )
