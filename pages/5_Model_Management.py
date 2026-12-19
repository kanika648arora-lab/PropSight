"""Page 5 — Model Training & Management with Safe Atomic Replacement."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.data_loader import DEFAULT_RAW_PATH, PROJECT_ROOT, list_available_datasets
from src.train_model import train_and_save_model
from src.ui import (
    ensure_standalone_page_setup,
    format_timestamp,
    get_model_bundle_cached,
)

ensure_standalone_page_setup("Model Training", "⚙️")

st.title("Model Training & Management")
st.caption("Inspect the active Linear Regression artifact and safely train or retrain on validated datasets.")

bundle = get_model_bundle_cached()
available_datasets = list_available_datasets()

top_left, top_right = st.columns([1.05, 1.0], gap="large")

with top_left:
    with st.container(border=True):
        st.subheader("Current Model Status")
        if bundle.available:
            meta = bundle.metadata or {}
            metrics = bundle.metrics or {}
            st.markdown(
                f"""
                <div style="background:#ECFDF5; border:1px solid #A7F3D0; border-radius:10px; padding:0.9rem 1rem; margin-bottom:0.85rem;">
                    <div style="font-weight:700; color:#065F46; font-size:1.0rem;">✓ Trained Model Available</div>
                    <div style="color:#334155; font-size:0.86rem; margin-top:0.2rem;">
                        Last Trained: <strong>{format_timestamp(meta.get('trained_at_utc'))}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write(f"**Algorithm:** {meta.get('algorithm', 'Linear Regression')}")
            st.write(f"**Dataset Source:** `{meta.get('dataset_source', 'dataset/raw/Bengaluru_House_Data.csv')}`")
            st.write(
                f"**Records:** {meta.get('train_records', 0):,} train · "
                f"{meta.get('test_records', 0):,} test ({meta.get('total_clean_records', 0):,} clean total)"
            )
            m_a, m_b, m_c = st.columns(3)
            m_a.metric("R² Score", f"{metrics.get('r2_score', 0.0):.4f}")
            m_b.metric("MAE", f"₹ {metrics.get('mae', 0.0):.2f} L")
            m_c.metric("RMSE", f"₹ {metrics.get('rmse', 0.0):.2f} L")
        else:
            st.markdown(
                """
                <div style="background:#FEF3C7; border:1px solid #FDE68A; border-radius:10px; padding:0.9rem 1rem; margin-bottom:0.85rem;">
                    <div style="font-weight:700; color:#92400E; font-size:1.0rem;">No Trained Model Loaded</div>
                    <div style="color:#78350F; font-size:0.86rem; margin-top:0.2rem;">
                        Select a validated dataset and run training to generate `models/house_price_model.pkl`.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

with top_right:
    with st.container(border=True):
        st.subheader("Retrain Linear Regression Pipeline")
        if not available_datasets:
            st.error("No CSV datasets found in `dataset/raw/` or `dataset/custom/`.")
            st.stop()

        def _rel_label(path: Path) -> str:
            try:
                return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
            except ValueError:
                return str(path)

        dataset_map = {_rel_label(p): p for p in available_datasets}
        default_key = _rel_label(DEFAULT_RAW_PATH)
        keys = list(dataset_map.keys())
        default_idx = keys.index(default_key) if default_key in keys else 0

        selected_ds_label = st.selectbox(
            "Select Validated Dataset",
            options=keys,
            index=default_idx,
            help="Datasets in dataset/raw/ and validated uploads in dataset/custom/.",
        )

        p1, p2, p3 = st.columns(3)
        with p1:
            test_pct = st.slider("Test Split (%)", min_value=10, max_value=35, value=20, step=5)
        with p2:
            random_state = st.number_input("Random State", min_value=0, max_value=9999, value=42, step=1)
        with p3:
            min_freq = st.number_input("Min Location Freq", min_value=2, max_value=50, value=10, step=1)

        st.info(
            "**Safe Model Replacement:** The new pipeline is trained, evaluated on unseen test data, and checked "
            "for valid finite outputs before replacing `models/house_price_model.pkl`. If any step fails, "
            "your existing working model remains untouched."
        )

        retrain_clicked = st.button("Retrain Model", type="primary", width="stretch")

if retrain_clicked:
    progress_bar = st.progress(0, text="Initializing safe model training...")
    status_placeholder = st.empty()

    def _on_progress(pct: int, message: str) -> None:
        progress_bar.progress(pct, text=message)
        status_placeholder.info(message)

    try:
        train_result = train_and_save_model(
            raw_dataset_path=dataset_map[selected_ds_label],
            test_size=test_pct / 100.0,
            random_state=int(random_state),
            min_location_frequency=int(min_freq),
            progress_callback=_on_progress,
        )
        st.cache_data.clear()
        st.cache_resource.clear()

        status_placeholder.success("Model training and validation completed successfully! Saved updated pipeline and metadata.")
        new_metrics = train_result["metrics"]
        new_meta = train_result["metadata"]
        clean_rep = new_meta["cleaning_summary"]

        with st.container(border=True):
            st.markdown("**Latest Retraining Evaluation Results (Unseen Test Split)**")
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("R² Score", f"{new_metrics['r2_score']:.4f}")
            r2.metric("MAE", f"₹ {new_metrics['mae']:.2f} L")
            r3.metric("RMSE", f"₹ {new_metrics['rmse']:.2f} L")
            r4.metric("MSE", f"{new_metrics['mse']:,.2f} L²")

            st.caption(
                f"Pipeline cleaned {clean_rep['raw_rows']:,} raw rows → {clean_rep['final_clean_rows']:,} clean records "
                f"({new_meta['train_records']:,} train / {new_meta['test_records']:,} test). "
                f"Removed {clean_rep['duplicates_removed']:,} duplicates and {clean_rep['outliers_removed']:,} structural/price outliers."
            )
    except Exception as exc:  # noqa: BLE001
        progress_bar.empty()
        status_placeholder.error(
            f"Retraining failed and was safely aborted: {exc}. Any previously saved working model remains intact."
        )
