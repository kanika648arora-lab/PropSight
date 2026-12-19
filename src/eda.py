"""Exploratory Data Analysis (EDA) computations and visual figures for PropSight."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

NAVY_PRIMARY = "#0F2942"
BLUE_ACCENT = "#2563EB"
BLUE_LIGHT = "#60A5FA"
GREEN_ACCENT = "#059669"
SLATE_MUTED = "#64748B"
GRID_COLOR = "#E2E8F0"

sns.set_theme(style="whitegrid", font_scale=0.95)


def _style_axes(ax: plt.Axes) -> None:
    """Apply consistent executive real-estate chart styling."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.8)
    ax.grid(axis="x", visible=False)
    ax.tick_params(colors="#334155", labelsize=9)
    ax.title.set_color(NAVY_PRIMARY)
    ax.title.set_fontweight("bold")
    ax.xaxis.label.set_color("#334155")
    ax.yaxis.label.set_color("#334155")


def compute_dashboard_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core KPI statistics from the actual loaded dataset."""
    price = pd.to_numeric(df["price"], errors="coerce").dropna()
    sqft = pd.to_numeric(df["total_sqft"], errors="coerce").dropna()
    locations = df["location"].dropna().astype(str).str.strip()

    return {
        "total_properties": int(len(df)),
        "avg_price_lakhs": float(price.mean()) if not price.empty else 0.0,
        "median_price_lakhs": float(price.median()) if not price.empty else 0.0,
        "min_price_lakhs": float(price.min()) if not price.empty else 0.0,
        "max_price_lakhs": float(price.max()) if not price.empty else 0.0,
        "avg_area_sqft": float(sqft.mean()) if not sqft.empty else 0.0,
        "median_area_sqft": float(sqft.median()) if not sqft.empty else 0.0,
        "unique_locations": int(locations.nunique()),
    }


def plot_price_distribution(df: pd.DataFrame) -> Figure:
    """Plot histogram and KDE of property prices (in INR Lakhs)."""
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=140)
    prices = pd.to_numeric(df["price"], errors="coerce").dropna()
    sns.histplot(
        prices,
        bins=36,
        kde=True,
        color=BLUE_ACCENT,
        edgecolor="#FFFFFF",
        alpha=0.82,
        line_kws={"linewidth": 2.0, "color": NAVY_PRIMARY},
        ax=ax,
    )
    mean_val = float(prices.mean())
    ax.axvline(mean_val, color=GREEN_ACCENT, linestyle="--", linewidth=1.6, label=f"Mean: ₹{mean_val:.1f} L")
    ax.set_title("House Price Distribution", fontsize=12, pad=10)
    ax.set_xlabel("Price (INR Lakhs)")
    ax.set_ylabel("Number of Properties")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0")
    _style_axes(ax)
    fig.tight_layout()
    return fig


def plot_area_distribution(df: pd.DataFrame) -> Figure:
    """Plot histogram and KDE of total property area (Sq Ft)."""
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=140)
    areas = pd.to_numeric(df["total_sqft"], errors="coerce").dropna()
    sns.histplot(
        areas,
        bins=36,
        kde=True,
        color="#0EA5E9",
        edgecolor="#FFFFFF",
        alpha=0.80,
        line_kws={"linewidth": 2.0, "color": NAVY_PRIMARY},
        ax=ax,
    )
    mean_val = float(areas.mean())
    ax.axvline(mean_val, color=NAVY_PRIMARY, linestyle="--", linewidth=1.6, label=f"Mean: {mean_val:,.0f} sq ft")
    ax.set_title("Property Area Distribution", fontsize=12, pad=10)
    ax.set_xlabel("Total Area (Sq Ft)")
    ax.set_ylabel("Number of Properties")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0")
    _style_axes(ax)
    fig.tight_layout()
    return fig


def plot_area_vs_price(df: pd.DataFrame, max_points: int = 2500) -> Figure:
    """Plot total_sqft against price with an OLS linear trendline."""
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=140)
    valid = df[["total_sqft", "price"]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(valid) > max_points:
        sample = valid.sample(n=max_points, random_state=42)
    else:
        sample = valid

    sns.regplot(
        data=sample,
        x="total_sqft",
        y="price",
        scatter_kws={"alpha": 0.35, "s": 18, "color": BLUE_ACCENT, "edgecolors": "none"},
        line_kws={"color": NAVY_PRIMARY, "linewidth": 2.0},
        ax=ax,
    )
    ax.set_title("Total Area vs House Price", fontsize=12, pad=10)
    ax.set_xlabel("Total Area (Sq Ft)")
    ax.set_ylabel("Price (INR Lakhs)")
    _style_axes(ax)
    fig.tight_layout()
    return fig


def plot_top_locations_price(df: pd.DataFrame, top_n: int = 12) -> Figure:
    """Plot average house price across the top N most frequent locations."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=140)
    work = df[["location", "price"]].copy()
    work["price"] = pd.to_numeric(work["price"], errors="coerce")
    work = work.dropna()

    summary = (
        work.groupby("location", as_index=False)
        .agg(avg_price=("price", "mean"), count=("price", "count"))
        .sort_values("count", ascending=False)
        .head(top_n)
        .sort_values("avg_price", ascending=True)
    )

    bars = ax.barh(summary["location"], summary["avg_price"], color=NAVY_PRIMARY, alpha=0.88, height=0.68)
    for bar, (_, row) in zip(bars, summary.iterrows()):
        ax.text(
            bar.get_width() + 1.5,
            bar.get_y() + bar.get_height() / 2.0,
            f"₹{row['avg_price']:.1f}L (n={int(row['count'])})",
            va="center",
            fontsize=8,
            color="#334155",
        )

    ax.set_xlim(0, max(summary["avg_price"].max() * 1.25, 10))
    ax.set_title(f"Average Price in Top {top_n} Active Locations", fontsize=12, pad=10)
    ax.set_xlabel("Average Price (INR Lakhs)")
    ax.set_ylabel("")
    _style_axes(ax)
    ax.grid(axis="x", color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.7)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_location_distribution(df: pd.DataFrame, top_n: int = 15) -> Figure:
    """Plot property listing counts for the top N locations."""
    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=140)
    counts = df["location"].dropna().astype(str).str.strip().value_counts().head(top_n).sort_values()

    bars = ax.barh(counts.index, counts.values, color=BLUE_ACCENT, alpha=0.85, height=0.68)
    for bar in bars:
        ax.text(
            bar.get_width() + 4,
            bar.get_y() + bar.get_height() / 2.0,
            f"{int(bar.get_width()):,}",
            va="center",
            fontsize=8,
            color="#334155",
        )

    ax.set_xlim(0, max(counts.max() * 1.15, 10))
    ax.set_title(f"Top {top_n} Locations by Property Volume", fontsize=12, pad=10)
    ax.set_xlabel("Number of Listings")
    ax.set_ylabel("")
    _style_axes(ax)
    ax.grid(axis="x", color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.7)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> Figure:
    """Plot Pearson correlation heatmap across numerical housing attributes."""
    candidate_cols = [col for col in ["total_sqft", "bhk", "bath", "balcony", "price"] if col in df.columns]
    numeric_df = df[candidate_cols].apply(pd.to_numeric, errors="coerce").dropna(how="all")

    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=140)
    corr = numeric_df.corr()
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        linewidths=0.8,
        linecolor="#FFFFFF",
        vmin=-0.2,
        vmax=1.0,
        square=True,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Numerical Feature Correlation Heatmap", fontsize=12, pad=12)
    ax.tick_params(colors="#1E293B", labelsize=9)
    fig.tight_layout()
    return fig


def plot_bhk_price_breakdown(df: pd.DataFrame) -> Figure:
    """Plot price distributions grouped by BHK bedroom count."""
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=140)
    work = df[["bhk", "price"]].apply(pd.to_numeric, errors="coerce").dropna()
    work = work[(work["bhk"] >= 1) & (work["bhk"] <= 6)].copy()
    work["bhk"] = work["bhk"].astype(int).astype(str) + " BHK"
    order = sorted(work["bhk"].unique(), key=lambda x: int(x.split()[0]))

    sns.boxplot(
        data=work,
        x="bhk",
        y="price",
        order=order,
        color=BLUE_LIGHT,
        fliersize=2.5,
        linewidth=1.2,
        ax=ax,
    )
    ax.set_title("Price Distribution by BHK Configuration", fontsize=12, pad=10)
    ax.set_xlabel("Configuration")
    ax.set_ylabel("Price (INR Lakhs)")
    _style_axes(ax)
    fig.tight_layout()
    return fig
