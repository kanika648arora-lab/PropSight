"""Model evaluation metrics, coefficient analysis, and diagnostic plots for PropSight."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

NAVY_PRIMARY = "#0F2942"
BLUE_ACCENT = "#2563EB"
GREEN_ACCENT = "#059669"
CORAL_NEGATIVE = "#DC2626"
GRID_COLOR = "#E2E8F0"

sns.set_theme(style="whitegrid", font_scale=0.95)


def _style_axes(ax: plt.Axes) -> None:
    """Apply consistent styling to evaluation diagnostic plots."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.8)
    ax.tick_params(colors="#334155", labelsize=9)
    ax.title.set_color(NAVY_PRIMARY)
    ax.title.set_fontweight("bold")
    ax.xaxis.label.set_color("#334155")
    ax.yaxis.label.set_color("#334155")


def compute_regression_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute R2, MAE, MSE, and RMSE strictly on test predictions."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    mse = float(mean_squared_error(y_true_arr, y_pred_arr))
    return {
        "r2_score": float(r2_score(y_true_arr, y_pred_arr)),
        "mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
    }


def _clean_feature_label(raw_name: str) -> str:
    """Convert Scikit-learn ColumnTransformer feature names into readable labels."""
    if raw_name.startswith("num__"):
        return raw_name.replace("num__", "Numeric: ", 1)
    if raw_name.startswith("loc__location_"):
        return raw_name.replace("loc__location_", "Location: ", 1)
    if raw_name.startswith("cat__area_type_"):
        return raw_name.replace("cat__area_type_", "Area Type: ", 1)
    if raw_name.startswith("cat__availability_status_"):
        return raw_name.replace("cat__availability_status_", "Availability: ", 1)
    return raw_name


def extract_feature_coefficients(pipeline: Pipeline) -> pd.DataFrame:
    """Extract sorted regression coefficients and clean labels from a fitted pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]

    raw_names = list(preprocessor.get_feature_names_out())
    coefs = np.asarray(regressor.coef_, dtype=float)

    df_coef = pd.DataFrame(
        {
            "raw_feature": raw_names,
            "feature": [_clean_feature_label(name) for name in raw_names],
            "coefficient": coefs,
            "abs_coefficient": np.abs(coefs),
        }
    ).sort_values("abs_coefficient", ascending=False, ignore_index=True)

    return df_coef


def plot_actual_vs_predicted(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    r2_val: float | None = None,
) -> Figure:
    """Plot Actual vs Predicted prices with a 45-degree reference diagonal."""
    fig, ax = plt.subplots(figsize=(6.6, 4.3), dpi=140)
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)

    ax.scatter(y_t, y_p, alpha=0.38, s=18, color=BLUE_ACCENT, edgecolors="none", label="Test Properties")
    low = float(min(y_t.min(), y_p.min(), 0.0))
    high = float(max(y_t.max(), y_p.max()))
    ax.plot([low, high], [low, high], color=NAVY_PRIMARY, linestyle="--", linewidth=1.8, label="Ideal Fit (y = x)")

    title = "Actual vs Predicted House Prices"
    if r2_val is not None:
        title += f" (R² = {r2_val:.4f})"
    ax.set_title(title, fontsize=12, pad=10)
    ax.set_xlabel("Actual Price (INR Lakhs)")
    ax.set_ylabel("Predicted Price (INR Lakhs)")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0")
    _style_axes(ax)
    fig.tight_layout()
    return fig


def plot_residuals_scatter(
    y_pred: np.ndarray | pd.Series,
    residuals: np.ndarray | pd.Series,
) -> Figure:
    """Plot residuals (actual - predicted) against predicted values."""
    fig, ax = plt.subplots(figsize=(6.6, 4.3), dpi=140)
    y_p = np.asarray(y_pred, dtype=float)
    res = np.asarray(residuals, dtype=float)

    ax.scatter(y_p, res, alpha=0.38, s=18, color="#0EA5E9", edgecolors="none")
    ax.axhline(0.0, color=NAVY_PRIMARY, linestyle="--", linewidth=1.6, label="Zero Residual")
    ax.set_title("Residuals vs Predicted Price", fontsize=12, pad=10)
    ax.set_xlabel("Predicted Price (INR Lakhs)")
    ax.set_ylabel("Residual (Actual - Predicted, Lakhs)")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0")
    _style_axes(ax)
    fig.tight_layout()
    return fig


def plot_residual_distribution(residuals: np.ndarray | pd.Series) -> Figure:
    """Plot histogram and KDE of test prediction residuals."""
    fig, ax = plt.subplots(figsize=(6.6, 4.3), dpi=140)
    res = np.asarray(residuals, dtype=float)
    sns.histplot(
        res,
        bins=40,
        kde=True,
        color=BLUE_ACCENT,
        edgecolor="#FFFFFF",
        alpha=0.80,
        line_kws={"color": NAVY_PRIMARY, "linewidth": 1.8},
        ax=ax,
    )
    ax.axvline(0.0, color=GREEN_ACCENT, linestyle="--", linewidth=1.6, label="Zero Error")
    ax.set_title("Residual Error Distribution", fontsize=12, pad=10)
    ax.set_xlabel("Residual (Actual - Predicted, INR Lakhs)")
    ax.set_ylabel("Property Count")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0")
    _style_axes(ax)
    fig.tight_layout()
    return fig


def plot_feature_coefficients(coef_df: pd.DataFrame, top_n: int = 16) -> Figure:
    """Plot top positive and negative Linear Regression feature coefficients."""
    pos = coef_df[coef_df["coefficient"] > 0].nlargest(top_n // 2, "coefficient")
    neg = coef_df[coef_df["coefficient"] < 0].nsmallest(top_n - len(pos), "coefficient")
    combined = pd.concat([neg, pos], ignore_index=True).sort_values("coefficient", ascending=True)

    fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=140)
    colors = [CORAL_NEGATIVE if val < 0 else GREEN_ACCENT for val in combined["coefficient"]]
    ax.barh(combined["feature"], combined["coefficient"], color=colors, alpha=0.88, height=0.68)
    ax.axvline(0.0, color="#475569", linewidth=1.1)

    ax.set_title("Top Linear Regression Feature Coefficients (INR Lakhs Impact)", fontsize=11.5, pad=10)
    ax.set_xlabel("Coefficient Magnitude (Lakhs)")
    ax.set_ylabel("")
    _style_axes(ax)
    ax.grid(axis="x", color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig
