from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

from src.config import FEATURE_OUTPUT_FILE, KEY_COLS, MODELS_DIR, TARGET_COL

MODEL_ARTIFACT_FILE = MODELS_DIR / "lgbm_demand_model.joblib"
METRICS_ARTIFACT_FILE = MODELS_DIR / "training_metrics.json"

DROP_COLS = {
    *KEY_COLS,
    TARGET_COL,
    "id",
    "is_missing_raw",
}


def compute_wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return 0.0
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def compute_rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true_c = np.clip(y_true, 0.0, None)
    y_pred_c = np.clip(y_pred, 0.0, None)
    return float(root_mean_squared_error(np.log1p(y_true_c), np.log1p(y_pred_c)))


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col not in DROP_COLS]


def evaluate_folds(df: pd.DataFrame, n_splits: int = 4) -> tuple[dict, lgb.LGBMRegressor, list[str]]:
    df_sorted = df.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)
    unique_dates = np.sort(df_sorted["date"].unique())

    if len(unique_dates) <= n_splits + 1:
        raise ValueError("Not enough unique dates for requested TimeSeriesSplit folds.")

    feature_cols = feature_cols_check = get_feature_cols(df_sorted)
    tscv = TimeSeriesSplit(n_splits=n_splits)

    fold_records: list[dict] = []
    last_model: lgb.LGBMRegressor | None = None

    for fold_idx, (train_date_idx, val_date_idx) in enumerate(tscv.split(unique_dates), start=1):
        train_dates = set(unique_dates[train_date_idx])
        val_dates = set(unique_dates[val_date_idx])

        train_df = df_sorted[df_sorted["date"].isin(train_dates)]
        val_df = df_sorted[df_sorted["date"].isin(val_dates)]

        X_train = train_df[feature_cols]
        y_train_log = np.log1p(train_df[TARGET_COL].clip(lower=0.0).to_numpy())

        X_val = val_df[feature_cols]
        y_val = val_df[TARGET_COL].clip(lower=0.0).to_numpy()
        y_val_log = np.log1p(y_val)

        # Baseline: 14-day lag seasonal reference (aligned with HORIZON_DAYS)
        naive_pred = (
            val_df["sales_lag_14"].fillna(0.0).clip(lower=0.0).to_numpy()
            if "sales_lag_14" in val_df.columns
            else np.zeros_like(y_val)
        )

        model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=63,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            subsample=0.8,
            subsample_freq=1,
            min_child_samples=50,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )

        model.fit(
            X_train,
            y_train_log,
            eval_set=[(X_val, y_val_log)],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )

        val_pred_log = model.predict(X_val)
        val_pred = np.expm1(val_pred_log).clip(min=0.0)

        record = {
            "fold": fold_idx,
            "val_start": str(pd.Timestamp(min(val_dates)).date()),
            "val_end": str(pd.Timestamp(max(val_dates)).date()),
            "val_rows": int(len(val_df)),
            "naive_rmsle": compute_rmsle(y_val, naive_pred),
            "naive_wape": compute_wape(y_val, naive_pred),
            "lgbm_rmsle": compute_rmsle(y_val, val_pred),
            "lgbm_wape": compute_wape(y_val, val_pred),
            "lgbm_mae": float(mean_absolute_error(y_val, val_pred)),
            "best_iteration": int(model.best_iteration_ or model.n_estimators),
        }
        fold_records.append(record)
        last_model = model

    assert last_model is not None
    summary = {
        "n_rows": int(len(df_sorted)),
        "n_features": len(feature_cols),
        "n_splits": n_splits,
        "mean_naive_rmsle": float(np.mean([r["naive_rmsle"] for r in fold_records])),
        "mean_naive_wape": float(np.mean([r["naive_wape"] for r in fold_records])),
        "mean_lgbm_rmsle": float(np.mean([r["lgbm_rmsle"] for r in fold_records])),
        "mean_lgbm_wape": float(np.mean([r["lgbm_wape"] for r in fold_records])),
        "mean_lgbm_mae": float(np.mean([r["lgbm_mae"] for r in fold_records])),
        "folds": fold_records,
    }
    return summary, last_model, feature_cols


def run_train(input_path: str | None = None, n_splits: int = 4) -> dict:
    src_path = FEATURE_OUTPUT_FILE if input_path is None else Path(input_path)
    df = pd.read_parquet(src_path)

    summary, model, feature_cols = evaluate_folds(df, n_splits=n_splits)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_cols": feature_cols}, MODEL_ARTIFACT_FILE)
    METRICS_ARTIFACT_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Mean CV -> Naive RMSLE: {summary['mean_naive_rmsle']:.4f} | "
        f"LGBM RMSLE: {summary['mean_lgbm_rmsle']:.4f} | "
        f"LGBM WAPE: {summary['mean_lgbm_wape']:.4f}"
    )
    print(f"Saved model to {MODEL_ARTIFACT_FILE} and metrics to {METRICS_ARTIFACT_FILE}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LightGBM demand forecast model.")
    parser.add_argument("--input-path", type=str, default=None)
    parser.add_argument("--n-splits", type=int, default=4)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_train(input_path=args.input_path, n_splits=args.n_splits)