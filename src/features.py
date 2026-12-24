from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from src.config import (
    FEATURE_OUTPUT_FILE,
    HORIZON_DAYS,
    KEY_COLS,
    PANEL_OUTPUT_FILE,
    TARGET_COL,
)

LAG_DAYS = (14, 21, 28, 56)
ROLL_WINDOWS = (7, 14, 28)


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    dt = out["date"]

    out["day_of_week"] = dt.dt.dayofweek.astype("int8")
    out["day_of_month"] = dt.dt.day.astype("int8")
    out["week_of_year"] = dt.dt.isocalendar().week.astype("int16")
    out["month"] = dt.dt.month.astype("int8")
    out["is_weekend"] = out["day_of_week"].isin([5, 6]).astype("int8")
    out["is_month_start"] = dt.dt.is_month_start.astype("int8")
    out["is_month_end"] = dt.dt.is_month_end.astype("int8")

    out["dow_sin"] = np.sin(2 * np.pi * out["day_of_week"] / 7.0).astype("float32")
    out["dow_cos"] = np.cos(2 * np.pi * out["day_of_week"] / 7.0).astype("float32")
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12.0).astype("float32")
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12.0).astype("float32")
    return out


def add_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    grouped_target = out.groupby(["store_nbr", "family"], observed=True)[TARGET_COL]

    out["_log_sales"] = np.log1p(out[TARGET_COL].clip(lower=0.0))
    grouped_log = out.groupby(["store_nbr", "family"], observed=True)["_log_sales"]

    for lag in LAG_DAYS:
        assert lag >= HORIZON_DAYS, f"Lag {lag} < horizon {HORIZON_DAYS} risks leakage."
        out[f"sales_lag_{lag}"] = grouped_target.shift(lag).astype("float32")
        out[f"log_sales_lag_{lag}"] = grouped_log.shift(lag).astype("float32")

    shifted_target = grouped_target.shift(HORIZON_DAYS)
    shifted_log = grouped_log.shift(HORIZON_DAYS)

    for win in ROLL_WINDOWS:
        out[f"sales_roll_mean_{win}"] = (
            shifted_target.groupby([out["store_nbr"], out["family"]], observed=True)
            .transform(lambda s: s.rolling(win, min_periods=1).mean())
            .astype("float32")
        )
        out[f"sales_roll_std_{win}"] = (
            shifted_target.groupby([out["store_nbr"], out["family"]], observed=True)
            .transform(lambda s: s.rolling(win, min_periods=2).std())
            .fillna(0.0)
            .astype("float32")
        )
        out[f"log_sales_roll_mean_{win}"] = (
            shifted_log.groupby([out["store_nbr"], out["family"]], observed=True)
            .transform(lambda s: s.rolling(win, min_periods=1).mean())
            .astype("float32")
        )

    grouped_promo = out.groupby(["store_nbr", "family"], observed=True)["onpromotion"]
    out["promo_lag_7"] = grouped_promo.shift(7).fillna(0).astype("float32")
    out["promo_roll_mean_14"] = (
        grouped_promo.shift(1)
        .groupby([out["store_nbr"], out["family"]], observed=True)
        .transform(lambda s: s.rolling(14, min_periods=1).mean())
        .fillna(0.0)
        .astype("float32")
    )

    if "oil_price" in out.columns:
        out["oil_diff_7"] = (out["oil_price"] - out["oil_price"].shift(7)).fillna(0.0).astype("float32")
        out["oil_roll_mean_14"] = (
            out["oil_price"].rolling(14, min_periods=1).mean().astype("float32")
        )

    for col in ("family", "city", "state", "type"):
        if col in out.columns:
            out[col] = out[col].astype("category")

    return out.drop(columns=["_log_sales"])


def run_features(input_path: str | None = None) -> pd.DataFrame:
    src_path = PANEL_OUTPUT_FILE if input_path is None else input_path
    df = pd.read_parquet(src_path)

    df = add_calendar_features(df)
    df = add_lag_and_rolling_features(df)

    max_lag = max(LAG_DAYS)
    df = df[df[f"sales_lag_{max_lag}"].notna()].copy()
    df = df.sort_values(KEY_COLS).reset_index(drop=True)

    FEATURE_OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FEATURE_OUTPUT_FILE, index=False)
    print(f"Saved {len(df):,} feature rows to {FEATURE_OUTPUT_FILE}")
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build leak-free forecasting features.")
    parser.add_argument("--input-path", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_features(args.input_path)