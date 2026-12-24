from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
SQL_DIR = PROJECT_ROOT / "sql"

# Input CSV filenames (Kaggle: Store Sales - Time Series Forecasting)
TRAIN_FILE = RAW_DATA_DIR / "train.csv"
STORES_FILE = RAW_DATA_DIR / "stores.csv"
OIL_FILE = RAW_DATA_DIR / "oil.csv"
HOLIDAYS_FILE = RAW_DATA_DIR / "holidays_events.csv"

# Output artifacts
PANEL_OUTPUT_FILE = PROCESSED_DATA_DIR / "daily_demand_panel.parquet"
FEATURE_OUTPUT_FILE = PROCESSED_DATA_DIR / "demand_features.parquet"

# Default subsetting for fast local training & iteration
DEFAULT_TOP_STORES = 6
DEFAULT_TOP_FAMILIES = 10
START_DATE = "2015-01-01"
HORIZON_DAYS = 14

KEY_COLS = ["date", "store_nbr", "family"]
TARGET_COL = "sales"