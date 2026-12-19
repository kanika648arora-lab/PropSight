"""PropSight — Streamlit Application Entrypoint & Navigation Router."""

from __future__ import annotations

import streamlit as st

from src.ui import (
    apply_custom_theme,
    render_sidebar_brand,
    render_sidebar_footer,
)

st.set_page_config(
    page_title="PropSight — House Price Prediction System",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.session_state["_via_app_router"] = True
apply_custom_theme()
render_sidebar_brand()

pages = [
    st.Page("pages/1_Dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True),
    st.Page("pages/2_Predict_House_Price.py", title="Predict House Price", icon=":material/calculate:"),
    st.Page("pages/3_Dataset_Explorer.py", title="Dataset Explorer", icon=":material/dataset:"),
    st.Page("pages/4_Model_Performance.py", title="Model Performance", icon=":material/monitoring:"),
    st.Page("pages/5_Model_Management.py", title="Model Training", icon=":material/settings:"),
]

current_page = st.navigation(pages)
render_sidebar_footer()
current_page.run()
