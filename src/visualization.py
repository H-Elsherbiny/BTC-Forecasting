"""Plotly chart builders for historical and forecasted BTC price."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


def build_forecast_figure(
    history_df: pd.DataFrame,
    future_forecast_df: pd.DataFrame,
    forecast_start: pd.Timestamp,
    model_name: str,
    show_sma: bool,
    sma_window: int,
    show_ema: bool,
    ema_span: int,
    backtest_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Create interactive chart with historical, backtest, and forecast data."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=history_df["ds"],
            y=history_df["y"],
            mode="lines",
            name="Historical Price",
            line={"color": "#1f77b4", "width": 2},
        )
    )

    if backtest_df is not None and not backtest_df.empty:
        fig.add_trace(
            go.Scatter(
                x=backtest_df["ds"],
                y=backtest_df["yhat"],
                mode="lines",
                name=f"Backtest {model_name} Prediction",
                line={"color": "#9467bd", "width": 1.5, "dash": "dot"},
            )
        )

    sma_col = f"SMA_{sma_window}"
    if show_sma and sma_col in history_df.columns:
        fig.add_trace(
            go.Scatter(
                x=history_df["ds"],
                y=history_df[sma_col],
                mode="lines",
                name=f"SMA ({sma_window})",
                line={"color": "#ff9999", "width": 1.5, "dash": "dot"},
            )
        )

    ema_col = f"EMA_{ema_span}"
    if show_ema and ema_col in history_df.columns:
        fig.add_trace(
            go.Scatter(
                x=history_df["ds"],
                y=history_df[ema_col],
                mode="lines",
                name=f"EMA ({ema_span})",
                line={"color": "#ff7f0e", "width": 1.5, "dash": "dash"},
            )
        )

    fig.add_trace(
        go.Scatter(
            x=future_forecast_df["ds"],
            y=future_forecast_df["yhat_upper"],
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=future_forecast_df["ds"],
            y=future_forecast_df["yhat_lower"],
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(44, 160, 44, 0.2)",
            line={"width": 0},
            name="Forecast Confidence Band",
            hoverinfo="skip",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=future_forecast_df["ds"],
            y=future_forecast_df["yhat"],
            mode="lines",
            name=f"Forecast ({model_name})",
            line={"color": "#2ca02c", "width": 2.5},
        )
    )

    fig.add_vline(
        x=pd.Timestamp(forecast_start),
        line_width=2,
        line_dash="dash",
        line_color="#d62728",
    )

    fig.add_annotation(
        x=pd.Timestamp(forecast_start),
        text="Forecast Start",
        showarrow=False,
        xanchor="center",
        yanchor="top",
        yshift=20,
        font={"color": "#d62728", "size": 12},
    )

    fig.update_layout(
        title="BTC/USD Price: Historical Data + Model Forecast",
        xaxis_title="Date",
        yaxis_title="Price (USD)",
        template="plotly_white",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
        height=600,
    )

    return fig

