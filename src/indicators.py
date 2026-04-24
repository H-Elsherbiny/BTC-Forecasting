"""Technical indicator utilities."""

from __future__ import annotations

import pandas as pd


def add_indicators(
    ts_df: pd.DataFrame,
    add_sma: bool,
    sma_window: int,
    add_ema: bool,
    ema_span: int,
) -> pd.DataFrame:
    """Return a copy of data with optional SMA and EMA features."""
    frame = ts_df.copy()
    if add_sma:
        frame[f"SMA_{sma_window}"] = frame["y"].rolling(window=sma_window, min_periods=1).mean()
    if add_ema:
        frame[f"EMA_{ema_span}"] = frame["y"].ewm(span=ema_span, adjust=False).mean()
    return frame
