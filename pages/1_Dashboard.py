"""Page 1 — Executive Dashboard for PropSight."""

from __future__ import annotations

import streamlit as st

from src.eda import (
    compute_dashboard_summary,
    plot_area_distribution,
    plot_area_vs_price,
    plot_price_distribution,
    plot_top_locations_price,
)
from src.predict import format_indian_currency
from src.ui import (
    HERO_BANNER_PATH,
    ensure_standalone_page_setup,
    format_timestamp,
    get_cleaned_dataset_cached,
    get_dataset_metadata_cached,
    get_image_base64,
    get_model_bundle_cached,
    get_raw_dataset_cached,
)

ensure_standalone_page_setup("Dashboard", "🏠")

hero_b64 = get_image_base64(str(HERO_BANNER_PATH))
hero_img_tag = (
    f'<img class="hv-hero-bg" src="data:image/jpeg;base64,{hero_b64}" alt="PropSight Real Estate Banner"/>'
    if hero_b64
    else ""
)
st.markdown(
    f"""
    <div class="hv-hero-wrap">
        {hero_img_tag}
        <div class="hv-hero-overlay">
            <div class="hv-hero-title">Welcome to PropSight</div>
            <p class="hv-hero-sub">
                Explore historical Bengaluru housing data, predict property valuations with Linear Regression,
                and inspect transparent model performance.
            </p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

df_clean = get_cleaned_dataset_cached()
df_raw = get_raw_dataset_cached()
dataset_meta = get_dataset_metadata_cached()
bundle = get_model_bundle_cached()

# Status bar (responsive CSS Grid so all 3 cards match height cleanly across widths)
if df_clean is not None:
    raw_count = len(df_raw) if df_raw is not None else len(df_clean)
    ds_status_html = (
        '<div class="hv-card" style="padding: 0.85rem 1rem; margin-bottom:0; height:100%; box-sizing:border-box;">'
        '<div class="hv-kpi-label">Dataset Status</div>'
        '<span class="hv-badge-ready">Loaded &amp; Validated</span>'
        f'<div class="hv-kpi-sub">{len(df_clean):,} analytical records (from {raw_count:,} raw)</div>'
        "</div>"
    )
else:
    ds_status_html = (
        '<div class="hv-card" style="padding: 0.85rem 1rem; margin-bottom:0; height:100%; box-sizing:border-box;">'
        '<div class="hv-kpi-label">Dataset Status</div>'
        '<span class="hv-badge-warn">Dataset Missing</span>'
        '<div class="hv-kpi-sub">Upload a valid CSV in Dataset Explorer or run acquisition.</div>'
        "</div>"
    )

if bundle.available:
    r2_val = bundle.metrics.get("r2_score")
    r2_str = f"R² = {r2_val:.4f}" if isinstance(r2_val, (int, float)) else "Pipeline loaded"
    model_status_html = (
        '<div class="hv-card" style="padding: 0.85rem 1rem; margin-bottom:0; height:100%; box-sizing:border-box;">'
        '<div class="hv-kpi-label">Model Training Status</div>'
        '<span class="hv-badge-ready">Trained &amp; Ready</span>'
        f'<div class="hv-kpi-sub">Linear Regression · {r2_str}</div>'
        "</div>"
    )
else:
    model_status_html = (
        '<div class="hv-card" style="padding: 0.85rem 1rem; margin-bottom:0; height:100%; box-sizing:border-box;">'
        '<div class="hv-kpi-label">Model Training Status</div>'
        '<span class="hv-badge-warn">Not Trained Yet</span>'
        '<div class="hv-kpi-sub">Visit Model Training to train the pipeline.</div>'
        "</div>"
    )

trained_date = format_timestamp(bundle.metadata.get("trained_at_utc")) if bundle.available else "Never"
source_name = (dataset_meta or {}).get("dataset_name", "Bengaluru House Price Dataset")
train_date_html = (
    '<div class="hv-card" style="padding: 0.85rem 1rem; margin-bottom:0; height:100%; box-sizing:border-box;">'
    '<div class="hv-kpi-label">Last Model Training Date</div>'
    f'<div style="font-size: 1.02rem; font-weight: 700; color: #0F2942;">{trained_date}</div>'
    f'<div class="hv-kpi-sub">Source: {source_name}</div>'
    "</div>"
)

st.markdown(
    f'<div class="hv-status-grid">{ds_status_html}{model_status_html}{train_date_html}</div>',
    unsafe_allow_html=True,
)

if df_clean is None:
    st.error(
        "No valid housing dataset is currently loaded. Please place `Bengaluru_House_Data.csv` in "
        "`dataset/raw/` or upload a validated CSV on the Dataset Explorer page."
    )
    st.stop()

summary = compute_dashboard_summary(df_clean)
avg_price_fmt = format_indian_currency(summary["avg_price_lakhs"])
min_price_fmt = format_indian_currency(summary["min_price_lakhs"])
max_price_fmt = format_indian_currency(summary["max_price_lakhs"])

kpi_cards = [
    ("Total Properties", f"{summary['total_properties']:,}", f"{summary['unique_locations']:,} localities"),
    ("Average House Price", avg_price_fmt["lakhs_str"], f"Median ₹ {summary['median_price_lakhs']:.1f} L"),
    ("Minimum Price", min_price_fmt["lakhs_str"], min_price_fmt["inr_exact"]),
    ("Maximum Price", max_price_fmt["primary"], f"₹ {summary['max_price_lakhs']:.0f} Lakhs"),
    ("Average Area", f"{summary['avg_area_sqft']:,.0f} sq ft", f"Median {summary['median_area_sqft']:,.0f} sq ft"),
]

kpi_html_parts = [
    f'<div class="hv-kpi-card"><div class="hv-kpi-label">{label}</div>'
    f'<div class="hv-kpi-value">{val}</div><div class="hv-kpi-sub">{sub}</div></div>'
    for label, val, sub in kpi_cards
]
st.markdown(f'<div class="hv-kpi-grid">{"".join(kpi_html_parts)}</div>', unsafe_allow_html=True)

chart_row1_col1, chart_row1_col2 = st.columns(2)
with chart_row1_col1:
    with st.container(border=True):
        st.pyplot(plot_price_distribution(df_clean), width="stretch")
with chart_row1_col2:
    with st.container(border=True):
        st.pyplot(plot_area_distribution(df_clean), width="stretch")

chart_row2_col1, chart_row2_col2 = st.columns(2)
with chart_row2_col1:
    with st.container(border=True):
        st.pyplot(plot_area_vs_price(df_clean), width="stretch")
with chart_row2_col2:
    with st.container(border=True):
        st.pyplot(plot_top_locations_price(df_clean, top_n=12), width="stretch")

st.info(
    "**Historical Scope Note:** Statistics above reflect the cleaned Bengaluru residential housing dataset "
    "(historical listings priced in INR Lakhs) used to train the Linear Regression pipeline, not live property quotes."
)
