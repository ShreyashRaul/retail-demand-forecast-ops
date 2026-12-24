from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import FEATURE_OUTPUT_FILE, HORIZON_DAYS, KEY_COLS, MODELS_DIR, PROCESSED_DATA_DIR, TARGET_COL
from src.train import MODEL_ARTIFACT_FILE, METRICS_ARTIFACT_FILE, get_feature_cols

RESTOCK_OUTPUT_FILE = PROCESSED_DATA_DIR / "restock_recommendations.csv"

SERVICE_LEVEL_Z = {
    0.80: 0.8416,
    0.90: 1.2816,
    0.95: 1.6449,
    0.98: 2.0537,
    0.99: 2.3263,
}


def get_z_score(service_level: float) -> float:
    if service_level in SERVICE_LEVEL_Z:
        return SERVICE_LEVEL_Z[service_level]
    raise ValueError(f"Unsupported service level {service_level}. Choose from {sorted(SERVICE_LEVEL_Z)}.")


def compute_inventory_schedule(
    forecasts_df: pd.DataFrame,
    lead_time_days: int = 7,
    service_level: float = 0.95,
    fallback_wape: float = 0.153,
    unit_holding_cost: float = 0.5,
    unit_stockout_cost: float = 4.0,
) -> pd.DataFrame:
    """Convert daily demand forecasts into safety stock, reorder point, and order quantities."""
    z = get_z_score(service_level)
    out = forecasts_df.copy()

    out["predicted_daily_demand"] = out["predicted_sales"].clip(lower=0.0)

    # Empirical demand std proxy from rolling std when available, floored by WAPE * demand
    if "sales_roll_std_28" in out.columns:
        sigma_daily = np.maximum(
            out["sales_roll_std_28"].fillna(0.0).to_numpy(),
            out["predicted_daily_demand"].to_numpy() * fallback_wape,
        )
    else:
        sigma_daily = out["predicted_daily_demand"].to_numpy() * fallback_wape

    out["sigma_daily"] = np.round(sigma_daily, 3)
    out["lead_time_demand"] = np.round(out["predicted_daily_demand"] * lead_time_days, 2)
    out["safety_stock"] = np.round(z * sigma_daily * math.sqrt(lead_time_days), 2)
    out["reorder_point"] = np.round(out["lead_time_demand"] + out["safety_stock"], 2)

    # Horizon restock target over lead time + review horizon (capped at sensible floor)
    target_stock = out["predicted_daily_demand"] * (lead_time_days + HORIZON_DAYS) + out["safety_stock"]
    current_proxy_stock = out["sales_lag_14"].fillna(0.0) if "sales_lag_14" in out.columns else 0.0
    out["recommended_order_qty"] = np.maximum(0.0, np.ceil(target_stock - current_proxy_stock))

    out["restock_alert"] = np.where(out["recommended_order_qty"] > 0, "REORDER", "OK")
    out["est_holding_cost_14d"] = np.round(out["safety_stock"] * unit_holding_cost, 2)
    out["est_stockout_exposure"] = np.round(
        np.maximum(0.0, out["lead_time_demand"] - out["reorder_point"]) * unit_stockout_cost,
        2,
    )
    return out


def run_inventory(
    lead_time_days: int = 7,
    service_level: float = 0.95,
    snapshot_days: int = HORIZON_DAYS,
) -> pd.DataFrame:
    df = pd.read_parquet(FEATURE_OUTPUT_FILE)
    artifact = joblib.load(MODEL_ARTIFACT_FILE)
    model = artifact["model"]
    feature_cols = artifact.get("feature_cols") or get_feature_cols(df)

    metrics = json.loads(METRICS_ARTIFACT_FILE.read_text(encoding="utf-8")) if METRICS_ARTIFACT_FILE.exists() else {}
    fallback_wape = float(metrics.get("mean_lgbm_wape", 0.153))

    latest_date = df["date"].max()
    cutoff_date = latest_date - pd.Timedelta(days=snapshot_days - 1)
    snap = df[df["date"] >= cutoff_date].copy()

    pred_log = model.predict(snap[feature_cols])
    snap["predicted_sales"] = np.expm1(pred_log).clip(min=0.0)

    schedule = compute_inventory_schedule(
        snap,
        lead_time_days=lead_time_days,
        service_level=service_level,
        fallback_wape=fallback_wape,
    )

    keep_cols = [c for c in [*KEY_COLS, TARGET_COL, "predicted_sales", "sigma_daily", "lead_time_demand", "safety_stock", "reorder_point", "recommended_order_qty", "restock_alert"] if c in schedule.columns]
    result = schedule[keep_cols].sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)

    RESTOCK_OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(RESTOCK_OUTPUT_FILE, index=False)
    print(f"Saved {len(result):,} restock rows to {RESTOCK_OUTPUT_FILE} (alerts: {(result['restock_alert'] == 'REORDER').sum():,})")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate safety stock and reorder-point CSV.")
    parser.add_argument("--lead-time-days", type=int, default=7)
    parser.add_argument("--service-level", type=float, default=0.95)
    parser.add_argument("--snapshot-days", type=int, default=HORIZON_DAYS)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_inventory(
        lead_time_days=args.lead_time_days,
        service_level=args.service_level,
        snapshot_days=args.snapshot_days,
    )