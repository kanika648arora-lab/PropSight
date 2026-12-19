"""Shared Streamlit styling, sidebar branding, formatting, and session state helpers."""

from __future__ import annotations

import base64
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src.data_loader import DEFAULT_RAW_PATH, PROJECT_ROOT, load_dataset_metadata, load_raw_dataset
from src.predict import ModelBundle, load_model_bundle
from src.preprocessing import DEFAULT_CLEANED_PATH, clean_housing_dataset, load_cleaned_dataset

ASSETS_DIR = PROJECT_ROOT / "assets"
HERO_BANNER_PATH = ASSETS_DIR / "hero_banner.jpg"
HOUSE_PREVIEW_PATH = ASSETS_DIR / "house_preview.jpg"
SIDEBAR_LOGO_PATH = ASSETS_DIR / "sidebar_logo.png"


def init_session_state() -> None:
    """Initialize shared Streamlit session keys safely across pages."""
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []
    if "latest_prediction" not in st.session_state:
        st.session_state["latest_prediction"] = None
    if "active_dataset_view" not in st.session_state:
        st.session_state["active_dataset_view"] = "Cleaned Model Dataset"


def format_timestamp(iso_str: str | None) -> str:
    """Format an ISO-8601 timestamp string into a clean human-readable date/time."""
    if not iso_str:
        return "Not Available"
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%b %d, %Y · %H:%M UTC")
    except ValueError:
        return str(iso_str)


@st.cache_data(show_spinner=False)
def get_image_base64(path_str: str) -> str | None:
    """Load a local image as base64 string for crisp HTML card embedding."""
    path = Path(path_str)
    if not path.exists():
        return None
    return base64.b64encode(path.read_bytes()).decode("ascii")


def apply_custom_theme() -> None:
    """Inject executive navy-and-slate real-estate analytics CSS and render sidebar branding."""
    init_session_state()

    st.markdown(
        """
        <style>
        /* Main application canvas */
        .stApp {
            background-color: #F6F8FB;
            color: #0F172A;
        }
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1260px;
        }

        /* Deep Navy Sidebar */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0B2138 0%, #102C49 60%, #0D253E 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }
        [data-testid="stSidebar"] * {
            color: #E2E8F0;
        }
        [data-testid="stSidebarHeader"] {
            padding-top: 1.1rem;
            padding-bottom: 0.7rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.12);
            margin-bottom: 0.5rem;
        }
        [data-testid="stSidebarHeader"] img {
            height: 2.75rem !important;
            width: auto !important;
        }
        [data-testid="stSidebarNav"] a {
            border-radius: 8px;
            margin: 2px 8px;
            padding: 0.45rem 0.75rem;
            transition: background-color 0.15s ease;
        }
        [data-testid="stSidebarNav"] a:hover {
            background-color: rgba(255, 255, 255, 0.10);
        }
        [data-testid="stSidebarNav"] a[aria-current="page"] {
            background-color: rgba(37, 99, 235, 0.28);
            border-left: 3px solid #60A5FA;
            font-weight: 600;
            color: #FFFFFF;
        }

        /* Typography */
        h1, h2, h3 {
            color: #0F2942;
            letter-spacing: -0.015em;
        }

        /* Executive Cards */
        .hv-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 1px 3px rgba(15, 41, 66, 0.05);
            margin-bottom: 0.9rem;
        }
        /* Responsive KPI & Status Grids */
        .hv-status-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(225px, 1fr));
            gap: 0.9rem;
            margin-bottom: 0.95rem;
        }
        .hv-kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
            gap: 0.9rem;
            margin-bottom: 1rem;
        }
        .hv-perf-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
            gap: 0.9rem;
            margin-bottom: 0.85rem;
        }
        .hv-kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #0F2942;
            border-radius: 12px;
            padding: 1rem 1.1rem;
            box-shadow: 0 1px 3px rgba(15, 41, 66, 0.05);
            height: 100%;
            box-sizing: border-box;
        }
        .hv-kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin-bottom: 0.35rem;
            white-space: nowrap;
        }
        .hv-kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0F2942;
            line-height: 1.2;
        }
        .hv-kpi-sub {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 0.25rem;
        }

        /* Tinted Performance Cards */
        .hv-metric-tint-blue {
            background-color: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-radius: 12px;
            padding: 1rem 1.15rem;
        }
        .hv-metric-tint-green {
            background-color: #ECFDF5;
            border: 1px solid #A7F3D0;
            border-radius: 12px;
            padding: 1rem 1.15rem;
        }
        .hv-metric-tint-slate {
            background-color: #F1F5F9;
            border: 1px solid #CBD5E1;
            border-radius: 12px;
            padding: 1rem 1.15rem;
        }
        .hv-metric-tint-amber {
            background-color: #FFFBEB;
            border: 1px solid #FDE68A;
            border-radius: 12px;
            padding: 1rem 1.15rem;
        }

        /* Prediction Result Highlight Card */
        .hv-result-card {
            background: linear-gradient(135deg, #ECFDF5 0%, #FFFFFF 100%);
            border: 1px solid #A7F3D0;
            border-left: 5px solid #059669;
            border-radius: 12px;
            padding: 1.35rem 1.4rem;
            box-shadow: 0 2px 6px rgba(5, 150, 105, 0.08);
        }
        .hv-badge-ready {
            display: inline-block;
            background-color: #DCFCE7;
            color: #166534;
            border: 1px solid #86EFAC;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
        }
        .hv-badge-warn {
            display: inline-block;
            background-color: #FEF3C7;
            color: #92400E;
            border: 1px solid #FDE68A;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
        }

        /* Hero Banner */
        .hv-hero-wrap {
            position: relative;
            border-radius: 14px;
            overflow: hidden;
            border: 1px solid #CBD5E1;
            margin-bottom: 1.15rem;
            background-color: #0F2942;
            min-height: 185px;
            box-shadow: 0 2px 8px rgba(15, 41, 66, 0.08);
        }
        .hv-hero-bg {
            position: absolute !important;
            inset: 0 !important;
            width: 100% !important;
            max-width: none !important;
            height: 100% !important;
            object-fit: cover !important;
            object-position: center 45% !important;
            display: block !important;
            opacity: 0.90;
            z-index: 0 !important;
            margin: 0 !important;
        }
        .hv-hero-overlay {
            position: relative;
            z-index: 1;
            width: 100%;
            min-height: 185px;
            background: linear-gradient(90deg, rgba(15, 41, 66, 0.94) 0%, rgba(15, 41, 66, 0.78) 52%, rgba(15, 41, 66, 0.18) 100%);
            display: flex;
            flex-direction: column;
            justify-content: center;
            padding: 1.6rem 2rem;
            box-sizing: border-box;
        }
        .hv-hero-title {
            color: #FFFFFF !important;
            font-size: 1.9rem;
            font-weight: 700;
            line-height: 1.2;
            margin: 0 0 0.45rem 0;
        }
        .hv-hero-sub {
            color: #E2E8F0 !important;
            font-size: 0.98rem;
            line-height: 1.45;
            max-width: 580px;
            margin: 0;
        }

        /* Primary CTA buttons */
        .stButton > button[kind="primary"] {
            background-color: #0F2942;
            border-color: #0F2942;
            color: #FFFFFF;
            font-weight: 600;
            border-radius: 8px;
            padding: 0.55rem 1.2rem;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #1E3A5F;
            border-color: #1E3A5F;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_brand() -> None:
    """Render consistent PropSight brand mark at the top of the sidebar."""
    if SIDEBAR_LOGO_PATH.exists():
        st.logo(str(SIDEBAR_LOGO_PATH), size="large")
    else:
        with st.sidebar:
            st.markdown(
                '<div style="font-size: 1.15rem; font-weight: 700; color: #FFFFFF;">PropSight</div>',
                unsafe_allow_html=True,
            )


def render_sidebar_footer() -> None:
    """Render sidebar footer with project slogan and historical scope note."""
    with st.sidebar:
        st.markdown(
            """
            <div style="margin-top: 2.2rem; padding-top: 1rem; border-top: 1px solid rgba(255,255,255,0.12);">
                <div style="font-size: 0.92rem; font-weight: 600; color: #F8FAFC; line-height: 1.35;">
                    Smarter Insights.<br/>Better Decisions.
                </div>
                <div style="font-size: 0.74rem; color: #94A3B8; margin-top: 0.45rem; line-height: 1.4;">
                    Linear Regression trained on historical Bengaluru housing records. Not live market quotes.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def ensure_standalone_page_setup(page_title: str, page_icon: str = "🏠") -> None:
    """Apply page config and theme only if a page script is run directly without app.py."""
    if not st.session_state.get("_via_app_router"):
        st.set_page_config(
            page_title=f"{page_title} · PropSight",
            page_icon=page_icon,
            layout="wide",
            initial_sidebar_state="expanded",
        )
        apply_custom_theme()
        render_sidebar_brand()
        render_sidebar_footer()


@st.cache_data(show_spinner=False)
def get_cleaned_dataset_cached() -> pd.DataFrame | None:
    """Load processed dataset if available, or clean from raw CSV on demand."""
    if DEFAULT_CLEANED_PATH.exists():
        return load_cleaned_dataset(DEFAULT_CLEANED_PATH)
    if DEFAULT_RAW_PATH.exists():
        raw = load_raw_dataset(DEFAULT_RAW_PATH)
        cleaned, _ = clean_housing_dataset(raw, save_cleaned=True)
        return cleaned
    return None


@st.cache_data(show_spinner=False)
def get_raw_dataset_cached() -> pd.DataFrame | None:
    """Load the preserved raw dataset if present."""
    if not DEFAULT_RAW_PATH.exists():
        return None
    return load_raw_dataset(DEFAULT_RAW_PATH)


@st.cache_data(show_spinner=False)
def get_dataset_metadata_cached() -> dict | None:
    """Load raw dataset provenance metadata if present."""
    return load_dataset_metadata()


@st.cache_resource(show_spinner=False)
def get_model_bundle_cached() -> ModelBundle:
    """Load the saved trained Linear Regression model bundle."""
    return load_model_bundle()
