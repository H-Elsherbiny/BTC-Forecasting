"""Forecast model wrappers for Prophet, SARIMA, and sklearn-based ML models."""

from __future__ import annotations

import pandas as pd
from pmdarima import auto_arima
from prophet import Prophet
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX


class ModelError(RuntimeError):
    """Raised when a forecasting model fails to train or predict."""


def _sanitize_steps(steps: list[int] | tuple[int, ...] | None) -> tuple[int, ...]:
    if not steps:
        return ()
    return tuple(sorted({int(step) for step in steps if int(step) > 0}))


def _build_feature_row(
    history_values: list[float],
    lag_steps: tuple[int, ...],
    rolling_windows: tuple[int, ...],
) -> dict[str, float]:
    feature_row: dict[str, float] = {}

    for lag in lag_steps:
        feature_row[f"lag_{lag}"] = float(history_values[-lag])

    for window in rolling_windows:
        feature_row[f"roll_mean_{window}"] = float(pd.Series(history_values[-window:]).mean())

    feature_row["last_value"] = float(history_values[-1])
    return feature_row


def _build_supervised_frame(
    series: pd.Series,
    lag_steps: tuple[int, ...],
    rolling_windows: tuple[int, ...],
) -> pd.DataFrame:
    max_required = max((*lag_steps, *rolling_windows, 1))
    rows: list[dict[str, float]] = []

    values = series.astype(float).tolist()
    for index in range(max_required, len(values)):
        history_values = values[:index]
        feature_row = _build_feature_row(history_values, lag_steps, rolling_windows)
        feature_row["target"] = float(values[index])
        rows.append(feature_row)

    if not rows:
        raise ModelError("Not enough history to build lagged ML features.")

    return pd.DataFrame(rows)


def forecast_with_random_forest(
    train_df: pd.DataFrame,
    periods: int,
    interval_width: float,
    lag_steps: tuple[int, ...] | None = None,
    rolling_windows: tuple[int, ...] | None = None,
    n_estimators: int = 300,
    max_depth: int | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Fit a Random Forest regressor on lag features and forecast recursively."""
    lag_steps = _sanitize_steps(lag_steps) or (1, 7, 14)
    rolling_windows = _sanitize_steps(rolling_windows) or (7, 14)

    series = train_df.set_index("ds")["y"].asfreq("D").astype(float)
    max_required = max((*lag_steps, *rolling_windows, 1))
    if len(series) <= max_required + 5:
        raise ModelError(
            "Not enough history for the selected lag and rolling-window features."
        )

    supervised = _build_supervised_frame(series, lag_steps, rolling_windows)
    feature_columns = [column for column in supervised.columns if column != "target"]

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(supervised[feature_columns], supervised["target"])

    in_sample_predictions = model.predict(supervised[feature_columns])
    residuals = supervised["target"].to_numpy() - in_sample_predictions
    residual_std = float(pd.Series(residuals).std(ddof=1)) if len(residuals) > 1 else 0.0
    z_score = norm.ppf(0.5 + interval_width / 2.0)

    history_values = series.tolist()
    forecast_rows: list[dict[str, float]] = []
    forecast_dates = pd.date_range(
        start=series.index[-1] + pd.Timedelta(days=1),
        periods=periods,
        freq="D",
    )

    for forecast_date in forecast_dates:
        feature_row = _build_feature_row(history_values, lag_steps, rolling_windows)
        prediction = float(model.predict(pd.DataFrame([feature_row]))[0])
        lower = prediction - z_score * residual_std
        upper = prediction + z_score * residual_std

        forecast_rows.append(
            {
                "ds": forecast_date,
                "yhat": prediction,
                "yhat_lower": lower,
                "yhat_upper": upper,
            }
        )
        history_values.append(prediction)

    return pd.DataFrame(forecast_rows).reset_index(drop=True)


def forecast_with_prophet(
    train_df: pd.DataFrame,
    periods: int,
    interval_width: float,
) -> pd.DataFrame:
    """Fit Prophet and forecast for a fixed number of daily periods."""
    model = Prophet(
        interval_width=interval_width,
        daily_seasonality=False,
        weekly_seasonality=True,
        yearly_seasonality=True,
    )
    model.fit(train_df)

    future = model.make_future_dataframe(periods=periods, freq="D")
    forecast = model.predict(future).tail(periods)

    return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].reset_index(drop=True)


def forecast_with_sarima(
    train_df: pd.DataFrame,
    periods: int,
    interval_width: float,
    order: tuple[int, int, int] | None = None,
    seasonal_order: tuple[int, int, int, int] | None = None,
) -> pd.DataFrame:
    """Fit SARIMA and forecast for a fixed number of daily periods.
    
    Args:
        train_df: DataFrame with 'ds' and 'y' columns
        periods: Number of periods to forecast
        interval_width: Confidence interval width
        order: Optional (p,d,q) tuple. If None, uses auto_arima for auto-tuning
        seasonal_order: Optional (P,D,Q,m) tuple. If None, uses weekly seasonality
    """
    series = train_df.set_index("ds")["y"].asfreq("D")
    alpha = 1.0 - interval_width
    seasonal_order = seasonal_order or (1, 1, 1, 7)

    if order is not None:
        # Use manual SARIMA order (statsmodels)
        p, d, q = order
        P, D, Q, m = seasonal_order
        fitted = SARIMAX(
            series,
            order=(p, d, q),
            seasonal_order=(P, D, Q, m),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        forecast_result = fitted.get_forecast(steps=periods)
        forecast_vals = forecast_result.predicted_mean
        conf_int = forecast_result.conf_int(alpha=alpha)
    else:
        # Use auto_arima for automatic SARIMA parameter selection (pmdarima)
        stepwise_model = auto_arima(
            series,
            start_p=0,
            start_d=0,
            start_q=0,
            start_P=0,
            start_D=0,
            start_Q=0,
            max_p=5,
            max_d=2,
            max_q=5,
            max_P=2,
            max_D=1,
            max_Q=2,
            seasonal=True,
            m=seasonal_order[-1],
            stepwise=True,
            suppress_warnings=True,
            information_criterion="aic",
            error_action="ignore",
        )
        fitted = stepwise_model.fit(series)
        
        # pmdarima uses predict() instead of get_forecast()
        forecast_vals, conf_int = fitted.predict(
            n_periods=periods,
            return_conf_int=True,
            alpha=alpha
        )

    future_dates = pd.date_range(
        start=series.index[-1] + pd.Timedelta(days=1),
        periods=periods,
        freq="D"
    )

    # Handle both array and Series outputs
    if isinstance(forecast_vals, pd.Series):
        forecast_vals_array = forecast_vals.values
    else:
        forecast_vals_array = forecast_vals

    if isinstance(conf_int, pd.DataFrame):
        lower_vals = conf_int.iloc[:, 0].values
        upper_vals = conf_int.iloc[:, 1].values
    else:
        lower_vals = conf_int[:, 0]
        upper_vals = conf_int[:, 1]

    frame = pd.DataFrame(
        {
            "ds": future_dates,
            "yhat": forecast_vals_array,
            "yhat_lower": lower_vals,
            "yhat_upper": upper_vals,
        }
    )
    return frame.reset_index(drop=True)


def generate_forecast(
    model_name: str,
    train_df: pd.DataFrame,
    periods: int,
    interval_width: float,
    order: tuple[int, int, int] | None = None,
    seasonal_order: tuple[int, int, int, int] | None = None,
    lag_steps: tuple[int, ...] | None = None,
    rolling_windows: tuple[int, ...] | None = None,
) -> pd.DataFrame:
    """Dispatch forecasting by model name.
    
    Args:
        model_name: "Prophet", "SARIMA", or "Random Forest"
        train_df: Training data with 'ds' and 'y' columns
        periods: Number of periods to forecast
        interval_width: Confidence interval width
        order: Optional (p,d,q) tuple for SARIMA. Ignored for Prophet.
        seasonal_order: Optional (P,D,Q,m) tuple for SARIMA. Ignored for Prophet.
        lag_steps: Lag features for Random Forest.
        rolling_windows: Rolling windows for Random Forest.
    """
    if model_name == "Prophet":
        return forecast_with_prophet(train_df, periods, interval_width)
    if model_name in {"ARIMA", "SARIMA"}:
        return forecast_with_sarima(train_df, periods, interval_width, order, seasonal_order)
    if model_name == "Random Forest":
        return forecast_with_random_forest(
            train_df,
            periods,
            interval_width,
            lag_steps=lag_steps,
            rolling_windows=rolling_windows,
        )
    raise ModelError(f"Unsupported model: {model_name}")
