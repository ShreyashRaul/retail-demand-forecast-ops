# Retail Demand Forecasting & Inventory Optimization Engine

An end-to-end time-series demand forecasting and inventory operations pipeline built on the Kaggle **Store Sales – Time Series Forecasting** (Corporación Favorita) dataset. It generates leak-free Store × Product Family forecasts with **LightGBM**, validates them with rolling **`TimeSeriesSplit`**, converts predictions into **safety stock & reorder points**, models the data in a **MySQL Star Schema**, and serves interactive restock alerts via **Streamlit**.

**Live App:** [Retail Demand Forecast & Restock Planner](https://retail-demand-forecast-ops-kcjdrng6vvhe8zkmxvkuqr.streamlit.app/Restock_Planner)  
**GitHub Repository:** [ShreyashRaul/retail-demand-forecast-ops](https://github.com/ShreyashRaul/retail-demand-forecast-ops)

---

## Key Features

- **Leak-Free Feature Engineering (`src/features.py`):** Builds calendar and cyclical encodings (`sin`/`cos`), promotion rolling signals, oil price diffs, and lag/rolling sales features shifted strictly past the 14-day forecast horizon (`sales_lag_14`, `21`, `28`, `56`).
- **Rolling Time-Series Validation (`src/train.py`):** Evaluates LightGBM (trained on `log1p(sales)`) against a 14-day seasonal naive baseline across 4 expanding `TimeSeriesSplit` folds using **RMSLE**, **WAPE**, and **MAE**.
- **Inventory Optimization (`src/inventory.py`):** Converts daily demand forecasts and residual volatility into **Lead-Time Demand**, **Safety Stock** (`z * sigma_daily * sqrt(lead_time)`), **Reorder Points**, and actionable `REORDER` / `OK` quantities exported to CSV.
- **SQL Star Schema & Ops Queries (`sql/`):** Defines dimension/fact tables (`dim_store`, `dim_product_family`, `dim_calendar`, `fact_daily_demand`, `fact_restock_recommendations`) with CTEs and window functions for bias tracking and store order-share analytics.
- **Interactive Streamlit Dashboard (`app/`):** Displays CV fold metrics alongside a filterable **Restock Planner** with Actual vs. Predicted demand plots and downloadable CSV purchase orders.

---

## Model Validation Results (`TimeSeriesSplit`, 4 Folds)

Evaluated on **54,120 feature rows** (39 features, 6 stores × 10 product families):

| Metric | Seasonal Naive Baseline | LightGBM | Relative Improvement |
| --- | :---: | :---: | :---: |
| **Mean RMSLE** (lower is better) | 0.7162 | **0.5443** | **-24.0%** |
| **Mean WAPE** (lower is better) | 0.1774 | **0.1531** | **-13.7%** |
| **Mean MAE** | — | **536.66** | — |

### Fold-by-Fold Breakdown

| Fold | Validation Window | Rows | Naive RMSLE | LGBM RMSLE | Naive WAPE | LGBM WAPE | LGBM MAE | Best Iter |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `2015-08-27` → `2016-02-22` | 10,800 | 1.1668 | 0.8326 | 0.1937 | 0.1711 | 586.84 | 59 |
| 2 | `2016-02-23` → `2016-08-20` | 10,800 | 0.2144 | 0.3206 | 0.1596 | 0.1489 | 489.49 | 56 |
| 3 | `2016-08-21` → `2017-02-16` | 10,800 | 1.2405 | 0.8535 | 0.2012 | 0.1797 | 659.36 | 60 |
| 4 | `2017-02-17` → `2017-08-15` | 10,800 | 0.2432 | **0.1703** | 0.1549 | **0.1126** | **410.94** | 326 |

> **Analytical Note:** Folds 1 and 3 span early-year/New Year calendar shifts (where store closures introduce zero-sales spikes that inflate log-scale RMSLE). On Fold 4 with full historical depth (`best_iteration = 326`), LightGBM cuts RMSLE to **0.1703** and WAPE to **0.1126**.

---

## Project Structure

```text
retail-demand-forecast-ops/
├── app/
│   ├── main.py                         # Overview dashboard & CV fold comparison
│   └── pages/
│       └── 1_Restock_Planner.py        # Store/family filters, plots & CSV export
├── data/
│   ├── raw/                            # Kaggle CSVs (gitignored)
│   └── processed/                      # Parquet panels & restock_recommendations_sample.csv
├── models/
│   ├── lgbm_demand_model.joblib        # Trained LightGBM artifact (gitignored)
│   └── training_metrics.json           # CV summary & fold metrics
├── sql/
│   ├── schema.sql                      # MySQL Star Schema DDL
│   └── queries.sql                     # Restock ranking, rolling bias & share CTEs
├── src/
│   ├── config.py                       # Paths, default subset & horizon constants
│   ├── ingest.py                       # Raw CSV -> daily_demand_panel.parquet
│   ├── features.py                     # Leak-free lags, rolling stats & calendar features
│   ├── train.py                        # TimeSeriesSplit CV & LightGBM training
│   ├── inventory.py                    # Safety stock, reorder points & CSV alerts
│   └── logger.py                       # Shared file/console pipeline logger
└── requirements.txt
```

---

## How to Run Locally

```powershell
# 1. Clone the repo and activate virtual environment
git clone [https://github.com/ShreyashRaul/retail-demand-forecast-ops.git](https://github.com/ShreyashRaul/retail-demand-forecast-ops.git)
cd retail-demand-forecast-ops
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place Kaggle CSVs (train.csv, stores.csv, oil.csv, holidays_events.csv) in data/raw/
#    Then run the end-to-end pipeline:
python -m src.ingest --top-stores 6 --top-families 10
python -m src.features
python -m src.train --n-splits 4
python -m src.inventory --lead-time-days 7 --service-level 0.95

# 4. Launch the Streamlit dashboard
streamlit run .\app\main.py
```

---

## SQL Integration

Load the processed snapshots into MySQL using `sql/schema.sql`, then run `sql/queries.sql` to:
1. Rank **immediate `REORDER` alerts** by recommended order quantity across stores and cities.
2. Compute a **7-day rolling forecast bias** (`predicted_sales - actual_sales`) using SQL window functions.
3. Calculate each store's **percentage share of total recommended order volume**.

---

## Tech Stack

- **Data & ML:** Python, Pandas, NumPy, LightGBM, Scikit-learn
- **Database & Analytics:** MySQL (Star Schema, CTEs, Window Functions)
- **Visualization & Deployment:** Streamlit, Matplotlib, Streamlit Community Cloud

---

## Author

**Shreyash Ashok Raul**  
[GitHub](https://github.com/ShreyashRaul) · [LinkedIn](https://www.linkedin.com/in/shreyash-raul-b4325a21b/)