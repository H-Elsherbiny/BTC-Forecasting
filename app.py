"""Streamlit app for BTC/USD time-series forecasting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import TARGET_DATASET_FILE
from src.data import (
    DataValidationError,
    download_kaggle_dataset,
    infer_datetime_column,
    infer_price_candidates,
    load_csv,
    prepare_time_series,
)
from src.evaluation import EvaluationError, run_backtest_and_forecast
from src.indicators import add_indicators
from src.visualization import build_forecast_figure


st.set_page_config(page_title="BTC Forecasting Portal", layout="wide")
st.title("Bitcoin Price Forecasting Portal")
st.caption("Time-series analysis with Kaggle BTC data, Prophet, SARIMA, Random Forest, and Plotly.")

with st.sidebar:
    st.header("Configuration")
    data_source = st.radio("Data source", ["Kaggle dataset", "Upload CSV"], index=0)
    model_name = st.selectbox("Model", ["Prophet", "SARIMA", "Random Forest"])
    
    if model_name == "SARIMA":
        st.subheader("SARIMA Hyperparameters")
        use_auto = st.checkbox("Use Auto ARIMA", value=True)
        
        if not use_auto:
            col1, col2, col3 = st.columns(3)
            with col1:
                p = st.slider("p (AR order)", min_value=0, max_value=5, value=1, step=1)
            with col2:
                d = st.slider("d (Differencing)", min_value=0, max_value=2, value=1, step=1)
            with col3:
                q = st.slider("q (MA order)", min_value=0, max_value=5, value=1, step=1)

            seasonal_col1, seasonal_col2, seasonal_col3, seasonal_col4 = st.columns(4)
            with seasonal_col1:
                P = st.slider("P (seasonal AR)", min_value=0, max_value=2, value=1, step=1)
            with seasonal_col2:
                D = st.slider("D (seasonal diff)", min_value=0, max_value=1, value=1, step=1)
            with seasonal_col3:
                Q = st.slider("Q (seasonal MA)", min_value=0, max_value=2, value=1, step=1)
            with seasonal_col4:
                m = st.slider("Seasonal period (m)", min_value=2, max_value=365, value=7, step=1)

            arima_order = (p, d, q)
            seasonal_order = (P, D, Q, m)
        else:
            arima_order = None
            seasonal_order = None
    else:
        arima_order = None
        seasonal_order = None

    if model_name == "Random Forest":
        st.subheader("Random Forest Features")
        lag_options = [1, 2, 3, 7, 14, 21, 28]
        window_options = [7, 14, 21, 28]
        lag_steps = st.multiselect(
            "Lag features",
            options=lag_options,
            default=[1, 7, 14],
        )
        rolling_windows = st.multiselect(
            "Rolling mean windows",
            options=window_options,
            default=[7, 14],
        )
    else:
        lag_steps = []
        rolling_windows = []
    
    horizon = st.slider("Forecast horizon (days)", min_value=7, max_value=180, value=30, step=1)
    confidence_percent = st.slider("Confidence interval (%)", min_value=80, max_value=99, value=95, step=1)
    interval_width = confidence_percent / 100.0

    st.subheader("Technical Indicators")
    show_sma = st.checkbox("Show SMA", value=False)
    sma_window = st.slider("SMA window", min_value=5, max_value=90, value=20, step=1)
    show_ema = st.checkbox("Show EMA", value=False)
    ema_span = st.slider("EMA span", min_value=5, max_value=90, value=20, step=1)


@st.cache_data
def _load_kaggle_cached() -> pd.DataFrame:
    """Cached loader for Kaggle dataset to avoid re-downloads."""
    with st.spinner("Loading dataset..."):
        csv_path = download_kaggle_dataset()
        st.info(f"Dataset loaded from: {csv_path}")
        return load_csv(csv_path)


def _load_uploaded_csv() -> pd.DataFrame:
    """Handle uploaded CSV files."""
    uploaded_file = st.file_uploader("Upload BTC CSV", type=["csv"])
    if uploaded_file is None:
        st.warning("Upload a CSV file or switch to Kaggle dataset mode.")
        st.stop()
    return load_csv(uploaded_file)


try:
    if data_source == "Kaggle dataset":
        raw_df = _load_kaggle_cached()
    else:
        raw_df = _load_uploaded_csv()
except Exception as exc:
    st.error(f"Data ingestion failed: {exc}")
    st.stop()

if raw_df.empty:
    st.error("Uploaded dataset is empty.")
    st.stop()

datetime_default = infer_datetime_column(raw_df)
all_columns = list(raw_df.columns)

with st.sidebar:
    st.subheader("Column Mapping")
    datetime_col = st.selectbox(
        "Timestamp column",
        options=all_columns,
        index=all_columns.index(datetime_default) if datetime_default in all_columns else 0,
    )

price_candidates = infer_price_candidates(raw_df)
if not price_candidates:
    st.error("No numeric price columns were found in this CSV.")
    st.stop()

preferred_price = next((c for c in price_candidates if c.lower() == "close"), price_candidates[0])
with st.sidebar:
    price_col = st.selectbox(
        "Price column",
        options=price_candidates,
        index=price_candidates.index(preferred_price),
    )

try:
    ts_df, missing_days = prepare_time_series(raw_df, datetime_col=datetime_col, price_col=price_col)
except DataValidationError as exc:
    st.error(f"Data validation failed: {exc}")
    st.stop()
except Exception as exc:
    st.error(f"Unexpected parsing error: {exc}")
    st.stop()

if missing_days > 0:
    st.warning(
        f"Detected {missing_days} missing calendar days and filled them using time interpolation."
    )
else:
    st.success("Data validated: chronology and daily continuity are ready for forecasting.")

view_df = add_indicators(
    ts_df,
    add_sma=show_sma,
    sma_window=sma_window,
    add_ema=show_ema,
    ema_span=ema_span,
)

with st.expander("Preview processed daily data"):
    st.dataframe(view_df.tail(20), width="stretch")

if st.button("Generate Forecast", type="primary"):
    try:
        results = run_backtest_and_forecast(
            ts_df=ts_df,
            model_name=model_name,
            horizon=horizon,
            interval_width=interval_width,
            order=arima_order,
            seasonal_order=seasonal_order,
            lag_steps=tuple(lag_steps),
            rolling_windows=tuple(rolling_windows),
        )
    except EvaluationError as exc:
        st.error(f"Evaluation failed: {exc}")
        st.stop()
    except Exception as exc:
        st.error(f"Forecast generation failed: {exc}")
        st.stop()

    metrics = results["metrics"]
    future_forecast = results["future_forecast"]
    forecast_start = results["forecast_start"]
    backtest_data = results["backtest"]

    col1, col2 = st.columns(2)
    col1.metric("MAE (USD)", f"{metrics['mae']:,.2f}")
    col2.metric("RMSE (USD)", f"{metrics['rmse']:,.2f}")

    fig = build_forecast_figure(
        history_df=view_df,
        future_forecast_df=future_forecast,
        forecast_start=forecast_start,
        model_name=model_name,
        show_sma=show_sma,
        sma_window=sma_window,
        show_ema=show_ema,
        ema_span=ema_span,
        backtest_df=backtest_data,
    )
    st.plotly_chart(fig, width='stretch')

    st.subheader("Future Forecast Values")
    out = future_forecast.copy()
    out["ds"] = out["ds"].dt.strftime("%Y-%m-%d")
    st.dataframe(out, width='stretch')
else:
    st.info("Set your configuration from the sidebar, then click Generate Forecast.")

