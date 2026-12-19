"""Page 3 — Dataset Explorer, Quality Diagnostics & Validated CSV Upload."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_loader import (
    CUSTOM_DATA_DIR,
    DEFAULT_RAW_PATH,
    list_available_datasets,
    load_raw_dataset,
    save_validated_custom_dataset,
)
from src.eda import (
    plot_area_distribution,
    plot_bhk_price_breakdown,
    plot_correlation_heatmap,
    plot_location_distribution,
    plot_price_distribution,
)
from src.preprocessing import DEFAULT_CLEANED_PATH, clean_housing_dataset, inspect_dataset, load_cleaned_dataset
from src.ui import (
    ensure_standalone_page_setup,
    format_timestamp,
    get_dataset_metadata_cached,
)

ensure_standalone_page_setup("Dataset Explorer", "📊")

st.title("Dataset Explorer")
st.caption("Inspect schema, missing values, duplicates, feature distributions, correlations, and validated CSV uploads.")

# Upload CSV card (safe validation before accepting)
with st.expander("Upload Custom Housing CSV (Optional)", expanded=False):
    st.markdown(
        "Uploaded files are validated against the Bengaluru housing schema "
        "(`area_type`, `availability`, `location`, `size`, `society`, `total_sqft`, `bath`, `balcony`, `price`) "
        "and numeric type checks. **Invalid CSV files are rejected without altering the active dataset or model.**"
    )
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"], key="explorer_csv_upload")
    if uploaded is not None:
        if st.button("Validate & Save Uploaded CSV", type="primary"):
            dest_path, val_result = save_validated_custom_dataset(uploaded.getvalue(), uploaded.name)
            if not val_result.is_valid or dest_path is None:
                st.error("CSV validation failed. Existing dataset and model remain untouched.")
                for err in val_result.errors:
                    st.write(f"- {err}")
            else:
                st.success(
                    f"Validated and saved `{dest_path.name}` ({val_result.row_count:,} rows, {val_result.column_count} columns) "
                    "into `dataset/custom/`. You can inspect it below or select it on the Model Training page."
                )
                if val_result.warnings:
                    for warn in val_result.warnings:
                        st.warning(warn)
                st.cache_data.clear()

# Dataset selector
dataset_choices: dict[str, tuple[str, Path]] = {}
if DEFAULT_CLEANED_PATH.exists():
    dataset_choices["Cleaned Model Dataset (processed)"] = ("cleaned", DEFAULT_CLEANED_PATH)
if DEFAULT_RAW_PATH.exists():
    dataset_choices["Raw Original Dataset (Bengaluru_House_Data.csv)"] = ("raw", DEFAULT_RAW_PATH)
for custom_csv in list_available_datasets():
    if custom_csv.parent == CUSTOM_DATA_DIR:
        dataset_choices[f"Custom Validated: {custom_csv.name}"] = ("raw", custom_csv)

if not dataset_choices:
    st.error("No datasets available in `dataset/raw/` or `dataset/processed/`.")
    st.stop()

sel_col1, sel_col2 = st.columns([2.2, 1.8])
with sel_col1:
    selected_label = st.selectbox("Active Dataset View", options=list(dataset_choices.keys()))

kind, chosen_path = dataset_choices[selected_label]
df_active = load_cleaned_dataset(chosen_path) if kind == "cleaned" else load_raw_dataset(chosen_path)

# For correlation / distribution plots on raw/custom CSVs, parse cleanly without saving over disk processed file
if kind == "raw":
    df_analytics, _ = clean_housing_dataset(df_active, save_cleaned=False)
else:
    df_analytics = df_active

inspection = inspect_dataset(df_active)
dataset_meta = get_dataset_metadata_cached() or {}

with sel_col2:
    st.markdown(
        f"""
        <div class="hv-card" style="padding: 0.7rem 1rem; margin-bottom:0;">
            <div style="font-size:0.78rem; font-weight:600; color:#64748B; text-transform:uppercase;">Dataset Provenance</div>
            <div style="font-size:0.86rem; color:#0F2942; font-weight:600;">{dataset_meta.get('dataset_name', 'Bengaluru House Price Dataset')}</div>
            <div style="font-size:0.76rem; color:#64748B;">License: {dataset_meta.get('license', 'CC0: Public Domain')} · Downloaded: {format_timestamp(dataset_meta.get('download_date_utc'))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Records", f"{inspection['row_count']:,}")
m2.metric("Columns", f"{inspection['column_count']}")
m3.metric("Missing Cells", f"{inspection['total_missing_cells']:,}")
m4.metric("Duplicate Rows", f"{inspection['duplicate_rows']:,}")

tab_preview, tab_stats, tab_viz, tab_corr = st.tabs(
    ["Data Preview", "Statistics & Quality", "Visualizations", "Correlation Analysis"]
)

with tab_preview:
    with st.container(border=True):
        f_col1, f_col2 = st.columns([2.0, 1.0])
        with f_col1:
            loc_query = st.text_input("Filter by location (contains)", placeholder="e.g. Whitefield, Indira Nagar")
        with f_col2:
            preview_rows = st.slider("Preview rows", min_value=10, max_value=200, value=25, step=5)

        view_df = df_active
        if loc_query.strip() and "location" in view_df.columns:
            mask = view_df["location"].fillna("").astype(str).str.contains(loc_query.strip(), case=False, regex=False)
            view_df = view_df.loc[mask]

        st.caption(f"Showing {min(preview_rows, len(view_df)):,} of {len(view_df):,} matching records")
        st.dataframe(view_df.head(preview_rows), width="stretch", hide_index=True)

    with st.container(border=True):
        st.markdown("**Column Names, Data Types & Missing Values**")
        st.dataframe(inspection["schema_table"], width="stretch", hide_index=True)

with tab_stats:
    with st.container(border=True):
        st.markdown("**Numerical Statistical Summary**")
        st.dataframe(inspection["numeric_summary"], width="stretch")

    q_col1, q_col2 = st.columns(2)
    with q_col1:
        with st.container(border=True):
            st.markdown("**Missing-Value Summary by Column**")
            missing_df = inspection["schema_table"][["Column", "Data Type", "Missing Count", "Missing (%)"]]
            st.dataframe(missing_df, width="stretch", hide_index=True)
    with q_col2:
        with st.container(border=True):
            st.markdown("**Duplicate & Data Quality Summary**")
            st.write(f"- **Total Records:** {inspection['row_count']:,}")
            st.write(f"- **Exact Duplicate Rows:** {inspection['duplicate_rows']:,}")
            st.write(f"- **Total Missing Values:** {inspection['total_missing_cells']:,}")
            st.write(f"- **Cleaned Analytical Rows (after preprocessing):** {len(df_analytics):,}")
            analysis_export = {
                "dataset_label": selected_label,
                "row_count": inspection["row_count"],
                "column_count": inspection["column_count"],
                "duplicate_rows": inspection["duplicate_rows"],
                "total_missing_cells": inspection["total_missing_cells"],
                "cleaned_analytical_rows": int(len(df_analytics)),
                "columns": inspection["schema_table"].to_dict(orient="records"),
            }
            st.download_button(
                label="Download Dataset Analysis (JSON)",
                data=json.dumps(analysis_export, indent=2).encode("utf-8"),
                file_name="dataset_analysis_summary.json",
                mime="application/json",
            )

with tab_viz:
    if df_analytics.empty:
        st.warning("No valid numerical rows available for visualization.")
    else:
        v1, v2 = st.columns(2)
        with v1:
            with st.container(border=True):
                st.pyplot(plot_price_distribution(df_analytics), width="stretch")
        with v2:
            with st.container(border=True):
                st.pyplot(plot_area_distribution(df_analytics), width="stretch")

        v3, v4 = st.columns(2)
        with v3:
            with st.container(border=True):
                st.pyplot(plot_bhk_price_breakdown(df_analytics), width="stretch")
        with v4:
            with st.container(border=True):
                st.pyplot(plot_location_distribution(df_active, top_n=15), width="stretch")

with tab_corr:
    if df_analytics.empty:
        st.warning("No valid numerical rows available for correlation analysis.")
    else:
        c_col1, c_col2 = st.columns([1.25, 1.0])
        with c_col1:
            with st.container(border=True):
                st.pyplot(plot_correlation_heatmap(df_analytics), width="stretch")
        with c_col2:
            with st.container(border=True):
                st.markdown("**Feature Correlations with Target (`price`)**")
                num_cols = [c for c in ["total_sqft", "bhk", "bath", "balcony", "price"] if c in df_analytics.columns]
                corr_series = df_analytics[num_cols].corr()["price"].drop("price").sort_values(ascending=False)
                corr_table = pd.DataFrame(
                    {"Feature": corr_series.index, "Pearson Correlation (r)": corr_series.values.round(4)}
                )
                st.dataframe(corr_table, width="stretch", hide_index=True)
                st.caption(
                    "Note: `price_per_sqft` is intentionally excluded from modeling features to prevent target leakage."
                )
