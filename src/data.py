"""Data loading, parsing, and validation utilities."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import kagglehub
import pandas as pd

from .config import DATASET_SLUG, TARGET_DATASET_FILE, LOCAL_DATASET_PATH, LOCAL_DATA_DIR


COMMON_DATE_COLUMNS = [
    "timestamp",
    "date",
    "datetime",
    "time",
    "open time",
    "close time",
]

COMMON_PRICE_COLUMNS = ["close", "open", "high", "low"]


class DataValidationError(ValueError):
    """Raised when input data cannot be parsed for forecasting."""


def download_kaggle_dataset() -> Path:
    """Check local cache first, then download from Kaggle if needed."""
    if LOCAL_DATASET_PATH.exists():
        return LOCAL_DATASET_PATH

    LOCAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    dataset_dir = Path(kagglehub.dataset_download(DATASET_SLUG))
    source_file = dataset_dir / TARGET_DATASET_FILE
    if not source_file.exists():
        raise FileNotFoundError(
            f"Expected file '{TARGET_DATASET_FILE}' was not found in {dataset_dir}."
        )
    
    shutil.copy2(source_file, LOCAL_DATASET_PATH)
    return LOCAL_DATASET_PATH


def load_csv(source: Any) -> pd.DataFrame:
    """Read a CSV from an uploaded object or local filesystem path."""
    return pd.read_csv(source)


def infer_datetime_column(df: pd.DataFrame) -> str | None:
    """Infer a likely datetime column name using common Kaggle conventions."""
    normalized = {col.lower().strip(): col for col in df.columns}
    for candidate in COMMON_DATE_COLUMNS:
        if candidate in normalized:
            return normalized[candidate]
    return None


def infer_price_candidates(df: pd.DataFrame) -> list[str]:
    """Return price columns prioritizing common OHLC names."""
    normalized = {col.lower().strip(): col for col in df.columns}
    ordered: list[str] = []

    for candidate in COMMON_PRICE_COLUMNS:
        if candidate in normalized:
            ordered.append(normalized[candidate])

    numeric_cols = [
        col
        for col in df.columns
        if pd.api.types.is_numeric_dtype(df[col]) and col not in ordered
    ]
    return ordered + numeric_cols


def prepare_time_series(
    df: pd.DataFrame,
    datetime_col: str,
    price_col: str,
) -> tuple[pd.DataFrame, int]:
    """Convert raw frame to daily time series with Prophet-compatible columns."""
    if datetime_col not in df.columns:
        raise DataValidationError(f"Datetime column '{datetime_col}' does not exist.")
    if price_col not in df.columns:
        raise DataValidationError(f"Price column '{price_col}' does not exist.")

    ts_df = df[[datetime_col, price_col]].copy()
    ts_df.columns = ["ds", "y"]
    ts_df["ds"] = pd.to_datetime(ts_df["ds"], errors="coerce", utc=True)
    ts_df["y"] = pd.to_numeric(ts_df["y"], errors="coerce")
    ts_df = ts_df.dropna(subset=["ds", "y"])

    if ts_df.empty:
        raise DataValidationError("No valid rows were found after parsing datetime and price.")

    ts_df = ts_df.sort_values("ds").drop_duplicates(subset=["ds"], keep="last")
    ts_df["ds"] = ts_df["ds"].dt.tz_convert(None)

    daily = (
        ts_df.set_index("ds")
        .resample("D")
        .last()
    )

    full_index = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    missing_days = int(full_index.difference(daily.index).shape[0])

    daily = daily.reindex(full_index)
    daily["y"] = daily["y"].interpolate(method="time").ffill().bfill()
    daily.index.name = "ds"
    out = daily.reset_index()

    if out["y"].isna().any():
        raise DataValidationError("Price series still contains missing values after interpolation.")

    return out, missing_days
