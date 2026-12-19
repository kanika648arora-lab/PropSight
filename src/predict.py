"""Model loading, input validation, Indian currency formatting, and inference for PropSight."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.preprocessing import MODEL_FEATURES
from src.train_model import (
    DEFAULT_COEF_PATH,
    DEFAULT_EVAL_DATA_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
)

OTHER_LOCATION_LABEL = "Other / Unlisted Location"


@dataclass
class ModelBundle:
    """Loaded trained pipeline alongside its verified metrics and metadata."""

    available: bool
    pipeline: Pipeline | None
    metrics: dict[str, Any]
    metadata: dict[str, Any]
    evaluation_data: pd.DataFrame | None
    coefficients: pd.DataFrame | None
    error_message: str | None = None


def format_indian_integer(amount: float) -> str:
    """Format a non-negative integer using Indian comma grouping (e.g. 85,40,000)."""
    rounded = int(round(max(amount, 0.0)))
    digits = str(rounded)
    if len(digits) <= 3:
        return digits
    last_three = digits[-3:]
    rest = digits[:-3]
    groups: list[str] = []
    while len(rest) > 2:
        groups.insert(0, rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.insert(0, rest)
    return ",".join(groups) + "," + last_three


def format_indian_currency(lakhs: float) -> dict[str, str]:
    """Convert price in INR Lakhs into clear Indian Rupee display strings."""
    safe_lakhs = max(float(lakhs), 0.0)
    rupees = safe_lakhs * 100000.0
    inr_exact = f"₹ {format_indian_integer(rupees)}"

    if safe_lakhs >= 100.0:
        crores = safe_lakhs / 100.0
        primary = f"₹ {crores:.2f} Cr"
        secondary = f"₹ {safe_lakhs:.2f} Lakhs ({inr_exact})"
    else:
        primary = f"₹ {safe_lakhs:.2f} Lakhs"
        crores = safe_lakhs / 100.0
        secondary = f"{inr_exact} (₹ {crores:.2f} Cr)"

    return {
        "primary": primary,
        "secondary": secondary,
        "inr_exact": inr_exact,
        "lakhs_str": f"₹ {safe_lakhs:.2f} L",
    }


def load_model_bundle(
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    metadata_path: Path = DEFAULT_METADATA_PATH,
) -> ModelBundle:
    """Load the saved Scikit-learn pipeline and associated JSON/CSV artifacts safely."""
    if not model_path.exists():
        return ModelBundle(
            available=False,
            pipeline=None,
            metrics={},
            metadata={},
            evaluation_data=None,
            coefficients=None,
            error_message=(
                f"Trained model file not found at '{model_path.name}'. "
                "Train the model in Model Training & Management first."
            ),
        )

    try:
        pipeline = joblib.load(model_path)
        metrics = (
            json.loads(metrics_path.read_text(encoding="utf-8"))
            if metrics_path.exists()
            else {}
        )
        metadata = (
            json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata_path.exists()
            else {}
        )
        eval_data = pd.read_csv(DEFAULT_EVAL_DATA_PATH) if DEFAULT_EVAL_DATA_PATH.exists() else None
        coef_df = pd.read_csv(DEFAULT_COEF_PATH) if DEFAULT_COEF_PATH.exists() else None
        return ModelBundle(
            available=True,
            pipeline=pipeline,
            metrics=metrics,
            metadata=metadata,
            evaluation_data=eval_data,
            coefficients=coef_df,
        )
    except Exception as exc:  # noqa: BLE001
        return ModelBundle(
            available=False,
            pipeline=None,
            metrics={},
            metadata={},
            evaluation_data=None,
            coefficients=None,
            error_message=f"Failed to load saved model artifact: {exc}",
        )


def validate_property_inputs(
    location: str,
    area_type: str,
    availability_status: str,
    total_sqft: float,
    bhk: int,
    bath: int,
    balcony: int,
) -> tuple[bool, list[str], list[str]]:
    """Validate property inputs against physical domain rules used during training."""
    errors: list[str] = []
    warnings: list[str] = []

    if not str(location).strip():
        errors.append("Please select a valid property location.")
    if not str(area_type).strip():
        errors.append("Please select a valid area type.")
    if not str(availability_status).strip():
        errors.append("Please select property availability status.")

    if not np.isfinite(total_sqft) or total_sqft < 300 or total_sqft > 10000:
        errors.append("Total area must be between 300 and 10,000 sq ft (matching training scope).")
    if bhk < 1 or bhk > 8:
        errors.append("Bedrooms (BHK) must be between 1 and 8.")
    if bath < 1 or bath > 10:
        errors.append("Bathrooms must be between 1 and 10.")
    if balcony < 0 or balcony > 4:
        errors.append("Balconies must be between 0 and 4.")

    if not errors:
        sqft_per_bhk = total_sqft / float(bhk)
        if sqft_per_bhk < 250:
            errors.append(
                f"Area per bedroom ({sqft_per_bhk:.0f} sq ft/BHK) is unrealistically small (< 250 sq ft/BHK)."
            )
        elif sqft_per_bhk < 300:
            warnings.append(
                f"Area per bedroom ({sqft_per_bhk:.0f} sq ft/BHK) is below the standard 300 sq ft/BHK training filter."
            )

        if bath > bhk + 2:
            warnings.append(
                "Bathrooms exceed BHK + 2, which lies outside typical residential layouts in the training set."
            )

    return len(errors) == 0, errors, warnings


def predict_house_price(
    inputs: dict[str, Any],
    bundle: ModelBundle | None = None,
) -> dict[str, Any]:
    """Generate a real house price prediction using the saved trained pipeline."""
    active_bundle = bundle or load_model_bundle()
    if not active_bundle.available or active_bundle.pipeline is None:
        raise RuntimeError(active_bundle.error_message or "Trained model is unavailable.")

    raw_location = str(inputs.get("location", "")).strip()
    model_location = "__infrequent_user_input__" if raw_location == OTHER_LOCATION_LABEL else raw_location

    area_type = str(inputs.get("area_type", "Super built-up Area")).strip()
    availability_status = str(inputs.get("availability_status", "Ready To Move")).strip()
    total_sqft = float(inputs.get("total_sqft", 0.0))
    bhk = int(inputs.get("bhk", 0))
    bath = int(inputs.get("bath", 0))
    balcony = int(inputs.get("balcony", 1))

    is_valid, errors, warnings = validate_property_inputs(
        location=raw_location,
        area_type=area_type,
        availability_status=availability_status,
        total_sqft=total_sqft,
        bhk=bhk,
        bath=bath,
        balcony=balcony,
    )
    if not is_valid:
        raise ValueError(" ".join(errors))

    feature_frame = pd.DataFrame(
        [
            {
                "location": model_location,
                "area_type": area_type,
                "availability_status": availability_status,
                "total_sqft": total_sqft,
                "bhk": bhk,
                "bath": bath,
                "balcony": balcony,
            }
        ],
        columns=MODEL_FEATURES,
    )

    raw_prediction = float(active_bundle.pipeline.predict(feature_frame)[0])
    if not np.isfinite(raw_prediction):
        raise RuntimeError("Model returned a non-finite prediction.")

    clamped = False
    estimated_lakhs = raw_prediction
    if estimated_lakhs < 5.0:
        clamped = True
        estimated_lakhs = 5.0
        warnings.append(
            f"Raw linear extrapolation ({raw_prediction:.2f} Lakhs) fell below realistic residential "
            "bounds for this compact input combination and was floored at ₹ 5.00 Lakhs."
        )

    currency = format_indian_currency(estimated_lakhs)
    price_per_sqft = (estimated_lakhs * 100000.0) / total_sqft

    return {
        "predicted_lakhs": round(estimated_lakhs, 2),
        "raw_model_output_lakhs": round(raw_prediction, 2),
        "predicted_rupees": round(estimated_lakhs * 100000.0, 0),
        "clamped_to_floor": clamped,
        "formatted_primary": currency["primary"],
        "formatted_secondary": currency["secondary"],
        "formatted_inr": currency["inr_exact"],
        "lakhs_str": currency["lakhs_str"],
        "implied_price_per_sqft": round(price_per_sqft, 0),
        "warnings": warnings,
        "inputs_used": {
            "location": raw_location,
            "area_type": area_type,
            "availability_status": availability_status,
            "total_sqft": total_sqft,
            "bhk": bhk,
            "bath": bath,
            "balcony": balcony,
        },
    }
