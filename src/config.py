"""Project configuration constants."""

from pathlib import Path

DATASET_SLUG = "imranbukhari/comprehensive-btcusd-1m-data"
TARGET_DATASET_FILE = "BTCUSD_1m_Combined_Index.csv"
MIN_POINTS_REQUIRED = 120

LOCAL_DATA_DIR = Path(__file__).parent.parent / "data"
LOCAL_DATASET_PATH = LOCAL_DATA_DIR / TARGET_DATASET_FILE
