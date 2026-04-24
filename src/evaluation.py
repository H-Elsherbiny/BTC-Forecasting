"""Backtesting and model evaluation helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from .config import MIN_POINTS_REQUIRED
from .models import generate_forecast


class EvaluationError(ValueError):
    """Raised when there is not enough data for robust evaluation."""


def compute_metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    """Compute MAE and RMSE in USD."""
    mae = mean_absolute_error(actual, predicted)
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    return {"mae": float(mae), "rmse": rmse}


def run_backtest_and_forecast(
    ts_df: pd.DataFrame,
    model_name: str,
    horizon: int,
    interval_width: float,
    order: tuple[int, int, int] | None = None,
    seasonal_order: tuple[int, int, int, int] | None = None,
    lag_steps: tuple[int, ...] | None = None,
    rolling_windows: tuple[int, ...] | None = None,
) -> dict[str, pd.DataFrame | dict[str, float] | pd.Timestamp]:
    """Run holdout backtest, metrics, and final future forecast.
    
    Args:
        ts_df: Time series data with 'ds' and 'y' columns
        model_name: "Prophet" or "ARIMA"
        horizon: Number of periods to forecast
        interval_width: Confidence interval width (0.8-0.99)
        order: Optional (p,d,q) tuple for SARIMA. If None, uses auto_arima
        seasonal_order: Optional (P,D,Q,m) tuple for SARIMA. If None, uses weekly seasonality
        lag_steps: Lag features for Random Forest.
        rolling_windows: Rolling windows for Random Forest.
    """
    if len(ts_df) < MIN_POINTS_REQUIRED:
        raise EvaluationError(
            f"At least {MIN_POINTS_REQUIRED} daily points are required; got {len(ts_df)}."
        )

    test_size = min(max(horizon, 14), max(14, int(len(ts_df) * 0.2)))
    if len(ts_df) <= test_size + 30:
        raise EvaluationError(
            "Dataset is too short for train/test split with stable forecasting."
        )

    train_df = ts_df.iloc[:-test_size].copy()
    test_df = ts_df.iloc[-test_size:].copy()

    backtest_pred = generate_forecast(
        model_name=model_name,
        train_df=train_df,
        periods=len(test_df),
        interval_width=interval_width,
        order=order,
        seasonal_order=seasonal_order,
        lag_steps=lag_steps,
        rolling_windows=rolling_windows,
    )

    merged = test_df.merge(backtest_pred, on="ds", how="inner")
    if merged.empty:
        raise EvaluationError("Backtest merge failed because forecast dates did not align.")

    metrics = compute_metrics(merged["y"], merged["yhat"])

    full_forecast = generate_forecast(
        model_name=model_name,
        train_df=ts_df,
        periods=horizon,
        interval_width=interval_width,
        order=order,
        seasonal_order=seasonal_order,
        lag_steps=lag_steps,
        rolling_windows=rolling_windows,
    )

    return {
        "metrics": metrics,
        "backtest": merged,
        "future_forecast": full_forecast,
        "forecast_start": ts_df["ds"].max(),
    }
