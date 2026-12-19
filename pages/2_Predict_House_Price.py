"""Page 2 — House Price Predictor, Property Comparison & Session History."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from src.predict import (
    OTHER_LOCATION_LABEL,
    format_indian_currency,
    predict_house_price,
)
from src.ui import (
    HOUSE_PREVIEW_PATH,
    ensure_standalone_page_setup,
    get_image_base64,
    get_model_bundle_cached,
)

ensure_standalone_page_setup("Predict House Price", "🔮")

st.title("House Price Predictor")
st.caption(
    "Enter residential property specifications to estimate market value using the trained Linear Regression pipeline."
)

bundle = get_model_bundle_cached()
if not bundle.available or bundle.pipeline is None:
    st.error(
        bundle.error_message
        or "No trained model found. Please train the Linear Regression model in **Model Training** first."
    )
    st.stop()

metadata = bundle.metadata or {}
locations = metadata.get("frequent_locations", ["Whitefield", "Indira Nagar", "Electronic City"])
location_options = sorted(locations) + [OTHER_LOCATION_LABEL]
area_types = metadata.get(
    "area_types",
    ["Super built-up Area", "Built-up Area", "Plot Area", "Carpet Area"],
)
availability_options = metadata.get(
    "availability_statuses",
    ["Ready To Move", "Under Construction / Scheduled"],
)

default_loc = "Whitefield" if "Whitefield" in location_options else location_options[0]
default_area_type = (
    "Super built-up Area" if "Super built-up Area" in area_types else area_types[0]
)
default_avail = (
    "Ready To Move" if "Ready To Move" in availability_options else availability_options[0]
)


def _init_form_defaults() -> None:
    defaults = {
        "pred_location": default_loc,
        "pred_sqft": 1200,
        "pred_bhk": 3,
        "pred_bath": 2,
        "pred_balcony": 2,
        "pred_area_type": default_area_type,
        "pred_avail": default_avail,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _reset_form_callback() -> None:
    st.session_state["pred_location"] = default_loc
    st.session_state["pred_sqft"] = 1200
    st.session_state["pred_bhk"] = 3
    st.session_state["pred_bath"] = 2
    st.session_state["pred_balcony"] = 2
    st.session_state["pred_area_type"] = default_area_type
    st.session_state["pred_avail"] = default_avail
    st.session_state["latest_prediction"] = None


_init_form_defaults()

form_col, result_col = st.columns([1.05, 1.0], gap="large")

with form_col:
    with st.container(border=True):
        st.subheader("Property Details")
        col_a, col_b = st.columns(2)
        with col_a:
            selected_location = st.selectbox(
                "Location",
                options=location_options,
                key="pred_location",
                help="Select a Bengaluru locality recognized by the trained model, or Other / Unlisted Location.",
            )
            selected_bhk = st.selectbox(
                "Bedrooms (BHK)",
                options=list(range(1, 9)),
                key="pred_bhk",
            )
            selected_balcony = st.selectbox(
                "Balconies",
                options=list(range(0, 5)),
                key="pred_balcony",
            )
        with col_b:
            selected_sqft = st.number_input(
                "Total Area (Sq Ft)",
                min_value=300,
                max_value=10000,
                step=25,
                key="pred_sqft",
                help="Valid training range: 300 to 10,000 sq ft.",
            )
            selected_bath = st.selectbox(
                "Bathrooms",
                options=list(range(1, 11)),
                key="pred_bath",
            )
            selected_area_type = st.selectbox(
                "Area Type",
                options=area_types,
                key="pred_area_type",
            )

        selected_avail = st.selectbox(
            "Availability Status",
            options=availability_options,
            key="pred_avail",
        )

        btn_col1, btn_col2 = st.columns([2.2, 1.0])
        with btn_col1:
            predict_clicked = st.button(
                "PREDICT HOUSE PRICE",
                type="primary",
                width="stretch",
            )
        with btn_col2:
            st.button(
                "Reset",
                on_click=_reset_form_callback,
                width="stretch",
            )

    if predict_clicked:
        with st.spinner("Generating prediction with trained Linear Regression pipeline..."):
            try:
                prediction = predict_house_price(
                    {
                        "location": selected_location,
                        "area_type": selected_area_type,
                        "availability_status": selected_avail,
                        "total_sqft": selected_sqft,
                        "bhk": selected_bhk,
                        "bath": selected_bath,
                        "balcony": selected_balcony,
                    },
                    bundle=bundle,
                )
                st.session_state["latest_prediction"] = prediction
                history_entry = {
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Location": selected_location,
                    "Area (Sq Ft)": int(selected_sqft),
                    "BHK": int(selected_bhk),
                    "Bath": int(selected_bath),
                    "Balcony": int(selected_balcony),
                    "Area Type": selected_area_type,
                    "Availability": selected_avail,
                    "Predicted Price (Lakhs)": prediction["predicted_lakhs"],
                    "Formatted Value": prediction["formatted_primary"],
                    "Exact INR": prediction["formatted_inr"],
                }
                st.session_state["prediction_history"].insert(0, history_entry)
            except ValueError as err:
                st.error(f"Input Validation Error: {err}")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Prediction Failed: {exc}")

with result_col:
    latest = st.session_state.get("latest_prediction")
    if latest is None:
        with st.container(border=True):
            st.subheader("Estimated Property Valuation")
            st.info(
                "Configure property details on the left and click **PREDICT HOUSE PRICE** to compute an "
                "estimate using the saved Linear Regression pipeline (`models/house_price_model.pkl`)."
            )
            house_b64 = get_image_base64(str(HOUSE_PREVIEW_PATH))
            if house_b64:
                st.markdown(
                    f'<div style="padding:0.25rem 0 0.35rem 0;"><img src="data:image/jpeg;base64,{house_b64}" style="width:100%; max-height:195px; object-fit:cover; border-radius:10px; border:1px solid #E2E8F0; display:block;" /></div>',
                    unsafe_allow_html=True,
                )
    else:
        house_b64 = get_image_base64(str(HOUSE_PREVIEW_PATH))
        img_html = (
            f'<img src="data:image/jpeg;base64,{house_b64}" style="width:125px; height:95px; object-fit:cover; border-radius:10px; border:1px solid #CBD5E1; flex-shrink:0;" />'
            if house_b64
            else ""
        )
        st.markdown(
            f"""
            <div class="hv-result-card">
                <div style="display:flex; justify-content:space-between; align-items:center; gap:1rem;">
                    <div>
                        <div style="font-size:0.82rem; font-weight:700; color:#065F46; text-transform:uppercase; letter-spacing:0.05em;">
                            ✓ Estimated Price
                        </div>
                        <div style="font-size:2.15rem; font-weight:800; color:#0F2942; margin:0.2rem 0;">
                            {latest['formatted_primary']}
                        </div>
                        <div style="font-size:0.95rem; color:#334155; font-weight:500;">
                            {latest['formatted_secondary']}
                        </div>
                        <div style="font-size:0.82rem; color:#475569; margin-top:0.35rem;">
                            Implied Rate: <strong>₹ {latest['implied_price_per_sqft']:,.0f} / sq ft</strong>
                        </div>
                    </div>
                    {img_html}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if latest.get("warnings"):
            for warn in latest["warnings"]:
                st.warning(warn)

        inputs_used = latest["inputs_used"]
        with st.container(border=True):
            st.markdown("**Property Details Used for Prediction**")
            d1, d2 = st.columns(2)
            with d1:
                st.write(f"**Location:** {inputs_used['location']}")
                st.write(f"**Total Area:** {inputs_used['total_sqft']:,.0f} sq ft")
                st.write(f"**Area Type:** {inputs_used['area_type']}")
            with d2:
                st.write(f"**Configuration:** {inputs_used['bhk']} BHK · {inputs_used['bath']} Bath")
                st.write(f"**Balconies:** {inputs_used['balcony']}")
                st.write(f"**Availability:** {inputs_used['availability_status']}")

        st.info(
            "**Disclaimer:** This valuation is a machine-learning estimate generated by a Linear Regression model "
            "trained on historical Bengaluru dataset patterns (not live market listings) and should not be treated as "
            "a guaranteed property appraisal."
        )

st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)

tab_compare, tab_history = st.tabs(["Side-by-Side Property Comparison", "Session Prediction History"])

with tab_compare:
    with st.container(border=True):
        st.markdown("**Compare Two Properties Side by Side**")
        st.caption("Evaluate how location, size, or layout differences affect predicted valuation.")
        comp_a, comp_b = st.columns(2, gap="large")
        with comp_a:
            st.markdown("##### Property A")
            a_loc = st.selectbox("Location (A)", options=location_options, index=location_options.index(default_loc), key="cmp_loc_a")
            a_sqft = st.number_input("Total Area Sq Ft (A)", min_value=300, max_value=10000, value=1200, step=50, key="cmp_sqft_a")
            a_c1, a_c2, a_c3 = st.columns(3)
            with a_c1:
                a_bhk = st.selectbox("BHK (A)", list(range(1, 9)), index=1, key="cmp_bhk_a")
            with a_c2:
                a_bath = st.selectbox("Bath (A)", list(range(1, 11)), index=1, key="cmp_bath_a")
            with a_c3:
                a_bal = st.selectbox("Balcony (A)", list(range(0, 5)), index=1, key="cmp_bal_a")
            a_type = st.selectbox("Area Type (A)", options=area_types, index=area_types.index(default_area_type), key="cmp_type_a")
            a_avail = st.selectbox("Availability (A)", options=availability_options, index=availability_options.index(default_avail), key="cmp_avail_a")

        with comp_b:
            st.markdown("##### Property B")
            b_default_idx = location_options.index("Indira Nagar") if "Indira Nagar" in location_options else 0
            b_loc = st.selectbox("Location (B)", options=location_options, index=b_default_idx, key="cmp_loc_b")
            b_sqft = st.number_input("Total Area Sq Ft (B)", min_value=300, max_value=10000, value=1500, step=50, key="cmp_sqft_b")
            b_c1, b_c2, b_c3 = st.columns(3)
            with b_c1:
                b_bhk = st.selectbox("BHK (B)", list(range(1, 9)), index=2, key="cmp_bhk_b")
            with b_c2:
                b_bath = st.selectbox("Bath (B)", list(range(1, 11)), index=2, key="cmp_bath_b")
            with b_c3:
                b_bal = st.selectbox("Balcony (B)", list(range(0, 5)), index=2, key="cmp_bal_b")
            b_type = st.selectbox("Area Type (B)", options=area_types, index=area_types.index(default_area_type), key="cmp_type_b")
            b_avail = st.selectbox("Availability (B)", options=availability_options, index=availability_options.index(default_avail), key="cmp_avail_b")

        if st.button("Compare Properties", type="primary"):
            try:
                res_a = predict_house_price(
                    {"location": a_loc, "area_type": a_type, "availability_status": a_avail, "total_sqft": a_sqft, "bhk": a_bhk, "bath": a_bath, "balcony": a_bal},
                    bundle=bundle,
                )
                res_b = predict_house_price(
                    {"location": b_loc, "area_type": b_type, "availability_status": b_avail, "total_sqft": b_sqft, "bhk": b_bhk, "bath": b_bath, "balcony": b_bal},
                    bundle=bundle,
                )
                diff_lakhs = res_b["predicted_lakhs"] - res_a["predicted_lakhs"]
                pct_diff = (diff_lakhs / res_a["predicted_lakhs"] * 100.0) if res_a["predicted_lakhs"] > 0 else 0.0

                m1, m2, m3 = st.columns(3)
                m1.metric("Property A Estimate", res_a["formatted_primary"], f"₹ {res_a['implied_price_per_sqft']:,.0f}/sq ft")
                m2.metric("Property B Estimate", res_b["formatted_primary"], f"₹ {res_b['implied_price_per_sqft']:,.0f}/sq ft")
                diff_fmt = format_indian_currency(abs(diff_lakhs))["primary"]
                sign_prefix = "+" if diff_lakhs >= 0 else "-"
                m3.metric("Difference (B vs A)", f"{sign_prefix}{diff_fmt}", f"{pct_diff:+.1f}%")

                comp_df = pd.DataFrame(
                    {
                        "Attribute": ["Location", "Total Area (Sq Ft)", "BHK", "Bathrooms", "Balconies", "Area Type", "Availability", "Estimated Price", "Implied Rate (₹/Sq Ft)"],
                        "Property A": [a_loc, f"{a_sqft:,}", str(a_bhk), str(a_bath), str(a_bal), a_type, a_avail, res_a["formatted_secondary"], f"₹ {res_a['implied_price_per_sqft']:,.0f}"],
                        "Property B": [b_loc, f"{b_sqft:,}", str(b_bhk), str(b_bath), str(b_bal), b_type, b_avail, res_b["formatted_secondary"], f"₹ {res_b['implied_price_per_sqft']:,.0f}"],
                    }
                )
                st.dataframe(comp_df, width="stretch", hide_index=True)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Comparison Error: {exc}")

with tab_history:
    history = st.session_state.get("prediction_history", [])
    with st.container(border=True):
        if not history:
            st.info("No predictions generated in this session yet.")
        else:
            hist_df = pd.DataFrame(history)
            st.dataframe(hist_df, width="stretch", hide_index=True)
            act1, act2, _ = st.columns([1.2, 1.0, 2.0])
            with act1:
                st.download_button(
                    label="Download Predictions CSV",
                    data=hist_df.to_csv(index=False).encode("utf-8"),
                    file_name="propsight_predictions.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with act2:
                if st.button("Clear History", width="stretch"):
                    st.session_state["prediction_history"] = []
                    st.rerun()
