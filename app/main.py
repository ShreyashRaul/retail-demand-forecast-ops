from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = PROJECT_ROOT / "models" / "training_metrics.json"
FULL_RESTOCK_PATH = PROJECT_ROOT / "data" / "processed" / "restock_recommendations.csv"
SAMPLE_RESTOCK_PATH = (
    PROJECT_ROOT / "data" / "processed" / "restock_recommendations_sample.csv"
)

st.set_page_config(
    page_title="Retail Demand Forecasting & Inventory Ops",
    layout="wide",
)

st.title("Retail Demand Forecasting & Inventory Optimization Engine")
st.caption(
    "Time-series LightGBM demand forecasting with TimeSeriesSplit validation, "
    "safety-stock math, and store/SKU restock alerts."
)


def resolve_restock_path() -> Path | None:
    if FULL_RESTOCK_PATH.exists():
        return FULL_RESTOCK_PATH
    if SAMPLE_RESTOCK_PATH.exists():
        return SAMPLE_RESTOCK_PATH
    return None


@st.cache_data
def load_metrics(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


metrics = load_metrics(METRICS_PATH)
restock_path = resolve_restock_path()
restock_df = load_csv(restock_path) if restock_path is not None else None

if metrics is None:
    st.warning(
        "Training metrics not found at `models/training_metrics.json`. "
        "Run `python -m src.train --n-splits 4` first."
    )
else:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean LGBM RMSLE", f"{metrics['mean_lgbm_rmsle']:.4f}")
    c2.metric("Naive Baseline RMSLE", f"{metrics['mean_naive_rmsle']:.4f}")
    c3.metric("Mean LGBM WAPE", f"{metrics['mean_lgbm_wape']:.4f}")
    c4.metric("Naive Baseline WAPE", f"{metrics['mean_naive_wape']:.4f}")

    st.subheader("Rolling TimeSeriesSplit Fold Comparison")
    folds_df = pd.DataFrame(metrics.get("folds", []))
    if not folds_df.empty:
        st.dataframe(folds_df, use_container_width=True, hide_index=True)

        fig, ax = plt.subplots(figsize=(9, 3.8))
        x = folds_df["fold"].astype(str)
        width = 0.36
        ax.bar(
            [i - width / 2 for i in range(len(x))],
            folds_df["naive_rmsle"],
            width=width,
            label="Naive RMSLE",
        )
        ax.bar(
            [i + width / 2 for i in range(len(x))],
            folds_df["lgbm_rmsle"],
            width=width,
            label="LightGBM RMSLE",
        )
        ax.set_xticks(range(len(x)))
        ax.set_xticklabels([f"Fold {f}" for f in x])
        ax.set_ylabel("RMSLE (lower is better)")
        ax.set_title("Validation RMSLE by Time Fold")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        st.pyplot(fig, clear_figure=True)

st.divider()
st.subheader("Latest Restock Snapshot Overview")

if restock_df is None or restock_df.empty:
    st.info(
        "No restock CSV found under `data/processed/`. "
        "Run `python -m src.inventory` locally or commit "
        "`data/processed/restock_recommendations_sample.csv` for Cloud."
    )
else:
    if restock_path == SAMPLE_RESTOCK_PATH:
        st.caption("Showing committed sample snapshot (`restock_recommendations_sample.csv`).")

    reorder_count = int((restock_df["restock_alert"] == "REORDER").sum())
    total_units = float(restock_df["recommended_order_qty"].sum())

    k1, k2, k3 = st.columns(3)
    k1.metric("Snapshot Rows", f"{len(restock_df):,}")
    k2.metric("REORDER Alerts", f"{reorder_count:,}")
    k3.metric("Total Recommended Order Qty", f"{total_units:,.0f}")

    st.caption("Use the left sidebar to filter stores, product families, and export CSV orders.")