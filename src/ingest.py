from __future__ import annotations

import argparse
import pandas as pd

from src.config import (
    HOLIDAYS_FILE,
    KEY_COLS,
    OIL_FILE,
    PANEL_OUTPUT_FILE,
    PROCESSED_DATA_DIR,
    START_DATE,
    STORES_FILE,
    TARGET_COL,
    TRAIN_FILE,
)


def load_raw_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(TRAIN_FILE, parse_dates=["date"])
    stores = pd.read_csv(STORES_FILE)
    oil = pd.read_csv(OIL_FILE, parse_dates=["date"])
    holidays = pd.read_csv(HOLIDAYS_FILE, parse_dates=["date"])
    return train, stores, oil, holidays


def filter_subset(
    train: pd.DataFrame,
    top_stores: int,
    top_families: int,
    start_date: str,
) -> pd.DataFrame:
    df = train[train["date"] >= pd.Timestamp(start_date)].copy()

    store_totals = df.groupby("store_nbr")[TARGET_COL].sum().nlargest(top_stores).index
    family_totals = df.groupby("family")[TARGET_COL].sum().nlargest(top_families).index

    return df[
        df["store_nbr"].isin(store_totals) & df["family"].isin(family_totals)
    ].copy()


def build_complete_calendar_panel(df: pd.DataFrame) -> pd.DataFrame:
    all_dates = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    stores = sorted(df["store_nbr"].unique())
    families = sorted(df["family"].unique())

    grid = pd.MultiIndex.from_product(
        [all_dates, stores, families],
        names=KEY_COLS,
    ).to_frame(index=False)

    panel = grid.merge(df, on=KEY_COLS, how="left")
    panel[TARGET_COL] = panel[TARGET_COL].fillna(0.0).clip(lower=0.0)
    panel["onpromotion"] = panel["onpromotion"].fillna(0).astype("int32")
    panel["is_missing_raw"] = panel["id"].isna().astype("int8")
    return panel.sort_values(KEY_COLS).reset_index(drop=True)


def attach_exogenous_features(
    panel: pd.DataFrame,
    stores: pd.DataFrame,
    oil: pd.DataFrame,
    holidays: pd.DataFrame,
) -> pd.DataFrame:
    # Store attributes
    store_cols = ["store_nbr", "city", "state", "type", "cluster"]
    panel = panel.merge(stores[store_cols], on="store_nbr", how="left")

    # Oil price forward-filled strictly across calendar dates
    oil_daily = (
        oil.sort_values("date")
        .set_index("date")["dcoilwtico"]
        .reindex(pd.date_range(panel["date"].min(), panel["date"].max(), freq="D"))
        .ffill()
        .bfill()
        .rename("oil_price")
        .reset_index()
        .rename(columns={"index": "date"})
    )
    panel = panel.merge(oil_daily, on="date", how="left")

    # National holiday indicator (excludes transferred rows marked transferred == True)
    national_holidays = holidays[
        (holidays["locale"] == "National") & (~holidays["transferred"].fillna(False))
    ][["date"]].drop_duplicates()
    national_holidays["is_national_holiday"] = 1

    panel = panel.merge(national_holidays, on="date", how="left")
    panel["is_national_holiday"] = panel["is_national_holiday"].fillna(0).astype("int8")
    return panel


def run_ingest(top_stores: int, top_families: int, start_date: str) -> pd.DataFrame:
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    train, stores, oil, holidays = load_raw_tables()
    subset = filter_subset(train, top_stores, top_families, start_date)
    panel = build_complete_calendar_panel(subset)
    panel = attach_exogenous_features(panel, stores, oil, holidays)

    assert not panel.duplicated(subset=KEY_COLS).any(), "Duplicate (date, store_nbr, family) keys found."

    panel.to_parquet(PANEL_OUTPUT_FILE, index=False)
    print(f"Saved {len(panel):,} rows to {PANEL_OUTPUT_FILE}")
    return panel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest and build daily demand panel.")
    parser.add_argument("--top-stores", type=int, default=6)
    parser.add_argument("--top-families", type=int, default=10)
    parser.add_argument("--start-date", type=str, default=START_DATE)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_ingest(
        top_stores=args.top_stores,
        top_families=args.top_families,
        start_date=args.start_date,
    )