# Bitcoin Price Forecasting Portal

Interactive Streamlit application for BTC/USD daily forecasting with statistical and machine learning models.

## Dataset

Kaggle source used by default:
- `imranbukhari/comprehensive-btcusd-1m-data`
- Required file: `BTCUSD_1m_Combined_Index.csv`

The app supports two data-source modes:
1. Kaggle dataset mode (auto-download + local project caching)
2. Manual CSV upload mode

## What Is Implemented

- Local dataset caching in `data/` to prevent repeated Kaggle downloads on Streamlit reruns.
- Robust column mapping flow:
  - Automatic datetime-column inference (with user override)
  - Price-column selection from numeric columns
- Daily time-series preparation pipeline:
  - Sort by timestamp
  - Drop invalid rows
  - Resample to daily frequency
  - Fill missing days using time interpolation + forward/backward fill
- Backtesting pipeline with holdout split and metrics:
  - MAE (USD)
  - RMSE (USD)
- Forecast visualization with Plotly:
  - Historical series
  - Backtest prediction trace
  - Forecast trace
  - Confidence band
  - Forecast-start vertical marker and annotation
- Optional technical indicators on chart:
  - SMA
  - EMA

## Forecast Models

### 1) Prophet
- Uses weekly and yearly seasonality.
- Provides probabilistic forecast intervals.

### 2) SARIMA
- Manual mode:
  - Non-seasonal order `(p, d, q)`
  - Seasonal order `(P, D, Q, m)`
- Auto mode:
  - Uses `pmdarima.auto_arima` with seasonal search enabled.

### 3) Random Forest (scikit-learn)
- Model: `RandomForestRegressor`
- Feature engineering:
  - Lag features (user-selectable in sidebar)
  - Rolling mean window features (user-selectable in sidebar)
  - Last observed value feature
- Recursive multi-step forecasting for future horizon generation.
- Confidence intervals estimated from in-sample residual dispersion.

## Sidebar Configuration

- Global:
  - Data source
  - Model selection (`Prophet`, `SARIMA`, `Random Forest`)
  - Forecast horizon (days)
  - Confidence interval (%)
- SARIMA-specific:
  - Auto ARIMA toggle
  - Manual `(p, d, q)` and `(P, D, Q, m)` controls when auto is disabled
- Random Forest-specific:
  - Lag feature multiselect
  - Rolling-window multiselect

## Project Structure

```text
.
├── app.py
├── requirements.txt
├── README.md
└── src
    ├── __init__.py
    ├── config.py
    ├── data.py
    ├── evaluation.py
    ├── indicators.py
    ├── models.py
    └── visualization.py
```

## Setup

1. Create and activate virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
streamlit run app.py
```

## Notes

- The app requires enough daily points for stable backtesting and forecasting.
- Different models capture different market behavior:
  - Prophet: trend/seasonality decomposition
  - SARIMA: autoregressive + seasonal structure
  - Random Forest: non-linear patterns from lagged and rolling features
