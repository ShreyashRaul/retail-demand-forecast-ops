from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FULL_RESTOCK_PATH = PROJECT_ROOT / "data" / "processed" / "restock_recommendations.csv"
SAMPLE_RESTOCK_PATH = (
    PROJECT_ROOT / "data" / "processed" / "restock_recommendations_sample.csv"
)

st.set_page_config(page_title="Restock Planner", layout="wide")
st.title("Restock Planner & Forecast Inspector")


def resolve_restock_path() -> Path | None:
    if FULL_RESTOCK_PATH.exists():
        return FULL_RESTOCK_PATH
    if SAMPLE_RESTOCK_PATH.exists():
        return SAMPLE_RESTOCK_PATH
    return None


restock_path = resolve_restock_path()
if restock_path is None:
    st.error(
        "Missing `data/processed/restock_recommendations.csv` and sample fallback. "
        "Run `python -m src.inventory --lead-time-days 7 --service-level 0.95` first."
    )
    st.stop()


@st.cache_data
def load_restock(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


df = load_restock(restock_path)
if restock_path == SAMPLE_RESTOCK_PATH:
    st.caption("Using sample snapshot (`restock_recommendations_sample.csv`).")

with st.sidebar:
    st.header("Filters")
    stores = sorted(df["store_nbr"].unique().tolist())
    families = sorted(df["family"].unique().tolist())

    selected_stores = st.multiselect("Store Number", stores, default=stores[:3])
    selected_families = st.multiselect("Product Family", families, default=families[:3])
    alert_filter = st.radio("Alert Status", ["ALL", "REORDER", "OK"], horizontal=True)

filtered = df.copy()
if selected_stores:
    filtered = filtered[filtered["store_nbr"].isin(selected_stores)]
if selected_families:
    filtered = filtered[filtered["family"].isin(selected_families)]
if alert_filter != "ALL":
    filtered = filtered[filtered["restock_alert"] == alert_filter]

m1, m2, m3 = st.columns(3)
m1.metric("Filtered Rows", f"{len(filtered):,}")
m2.metric("Reorder Alerts", f"{int((filtered['restock_alert'] == 'REORDER').sum()):,}")
m3.metric("Order Units Needed", f"{float(filtered['recommended_order_qty'].sum()):,.0f}")

if not filtered.empty:
    st.subheader("Actual vs. Predicted Daily Demand")
    series_df = (
        filtered.groupby("date", as_index=False)[["sales", "predicted_sales", "reorder_point"]]
        .sum()
        .sort_values("date")
    )

    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(series_df["date"], series_df["sales"], label="Actual Sales", marker="o", markersize=3)
    ax.plot(
        series_df["date"],
        series_df["predicted_sales"],
        label="Predicted Sales (LightGBM)",
        marker="x",
        markersize=4,
    )
    ax.set_ylabel("Units")
    ax.set_xlabel("Date")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.35)
    st.pyplot(fig, clear_figure=True)

    st.subheader("Restock Schedule Table")
    st.dataframe(
        filtered.sort_values(["recommended_order_qty", "date"], ascending=[False, True]),
        use_container_width=True,
        hide_index=True,
    )

    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Restock CSV",
        data=csv_bytes,
        file_name="filtered_restock_plan.csv",
        mime="text/csv",
    )
else:
    st.info("No rows match the current filter selection.")