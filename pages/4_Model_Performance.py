"""Page 4 — Model Performance, Diagnostic Plots & Coefficient Analysis."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.evaluation import (
    plot_actual_vs_predicted,
    plot_feature_coefficients,
    plot_residual_distribution,
    plot_residuals_scatter,
)
from src.ui import (
    ensure_standalone_page_setup,
    format_timestamp,
    get_model_bundle_cached,
)

ensure_standalone_page_setup("Model Performance", "📈")

st.title("Model Performance")
st.caption("Evaluation metrics, diagnostic residual plots, and feature coefficients computed on the unseen 20% test set.")

bundle = get_model_bundle_cached()
if not bundle.available or not bundle.metrics:
    st.warning(
        bundle.error_message
        or "No trained model evaluation metrics found yet. Please train the model on the **Model Training** page."
    )
    st.stop()

metrics = bundle.metrics
metadata = bundle.metadata or {}

r2_score_val = float(metrics.get("r2_score", 0.0))
mae_val = float(metrics.get("mae", 0.0))
rmse_val = float(metrics.get("rmse", 0.0))
mse_val = float(metrics.get("mse", 0.0))

# Top 4 color-tinted metric cards (responsive CSS grid)
st.markdown(
    f"""
    <div class="hv-perf-grid">
        <div class="hv-metric-tint-blue">
            <div class="hv-kpi-label">R² Score</div>
            <div class="hv-kpi-value">{r2_score_val:.4f}</div>
            <div class="hv-kpi-sub">Explained variance on test set</div>
        </div>
        <div class="hv-metric-tint-green">
            <div class="hv-kpi-label">MAE</div>
            <div class="hv-kpi-value">₹ {mae_val:.2f} L</div>
            <div class="hv-kpi-sub">Mean Absolute Error (Lakhs)</div>
        </div>
        <div class="hv-metric-tint-slate">
            <div class="hv-kpi-label">RMSE</div>
            <div class="hv-kpi-value">₹ {rmse_val:.2f} L</div>
            <div class="hv-kpi-sub">Root Mean Squared Error</div>
        </div>
        <div class="hv-metric-tint-amber">
            <div class="hv-kpi-label">MSE</div>
            <div class="hv-kpi-value">{mse_val:,.2f} L²</div>
            <div class="hv-kpi-sub">Mean Squared Error</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Model Metadata Summary Strip
with st.container(border=True):
    st.markdown("**Trained Model Specification**")
    info1, info2, info3, info4 = st.columns(4)
    with info1:
        st.write(f"**Algorithm:** Linear Regression")
        st.write(f"**Status:** {metadata.get('model_status', 'Trained & Ready')}")
    with info2:
        st.write(f"**Training Records:** {metadata.get('train_records', 0):,}")
        st.write(f"**Testing Records:** {metadata.get('test_records', 0):,}")
    with info3:
        st.write(f"**Encoded Features:** {metadata.get('encoded_feature_count', 0)}")
        st.write(f"**Intercept:** ₹ {metadata.get('intercept_lakhs', 0.0):.2f} L")
    with info4:
        st.write(f"**Trained Date:** {format_timestamp(metadata.get('trained_at_utc'))}")
        st.write(f"**Random State:** {metadata.get('random_state', 42)}")

    features_used = metadata.get("features_used", [])
    if features_used:
        st.caption(f"Input Features Used: `{'`, `'.join(features_used)}` → Target: `{metadata.get('target_variable', 'price')}` (INR Lakhs)")

# Diagnostic Plots
eval_df = bundle.evaluation_data
coef_df = bundle.coefficients

if eval_df is not None and not eval_df.empty:
    row1_c1, row1_c2 = st.columns(2)
    with row1_c1:
        with st.container(border=True):
            st.pyplot(
                plot_actual_vs_predicted(
                    eval_df["actual_price"],
                    eval_df["predicted_price"],
                    r2_val=r2_score_val,
                ),
                width="stretch",
            )
    with row1_c2:
        with st.container(border=True):
            st.pyplot(
                plot_residual_distribution(eval_df["residual"]),
                width="stretch",
            )

    row2_c1, row2_c2 = st.columns(2)
    with row2_c1:
        with st.container(border=True):
            st.pyplot(
                plot_residuals_scatter(
                    eval_df["predicted_price"],
                    eval_df["residual"],
                ),
                width="stretch",
            )
    with row2_c2:
        with st.container(border=True):
            if coef_df is not None and not coef_df.empty:
                st.pyplot(plot_feature_coefficients(coef_df, top_n=16), width="stretch")
            else:
                st.info("Feature coefficients CSV not found.")
else:
    st.info("Test evaluation prediction data (`test_evaluation_data.csv`) is not available. Retrain the model to regenerate diagnostic plots.")

# Coefficients Table & Downloads
with st.container(border=True):
    st.markdown("**Feature Coefficient Inspection & Metric Downloads**")
    dl_col1, dl_col2, _ = st.columns([1.45, 1.45, 1.1])
    with dl_col1:
        st.download_button(
            label="Download Metrics (JSON)",
            data=json.dumps({"metrics": metrics, "metadata": metadata}, indent=2).encode("utf-8"),
            file_name="propsight_model_metrics.json",
            mime="application/json",
            width="stretch",
        )
    if coef_df is not None and not coef_df.empty:
        with dl_col2:
            st.download_button(
                label="Download Coefficients (CSV)",
                data=coef_df.to_csv(index=False).encode("utf-8"),
                file_name="propsight_feature_coefficients.csv",
                mime="text/csv",
                width="stretch",
            )
        with st.expander("View All Encoded Linear Regression Coefficients"):
            display_coefs = coef_df[["feature", "coefficient"]].rename(
                columns={"feature": "Feature", "coefficient": "Coefficient (Lakhs)"}
            )
            st.dataframe(display_coefs, width="stretch", hide_index=True)
