"""Ticker-agnostic feature engineering for the stock demo.

This module is used by BOTH sides of the demo and must stay in sync:

  * the Streamlit app      -> builds the feature vector sent to the model
  * the training notebook  -> builds the training matrix

All features are *relative* (returns, gaps to moving averages, RSI, volume
ratios) rather than absolute prices. That makes them comparable across
tickers, so ONE model can serve the whole watchlist, and it keeps the
prediction target (next-day return) stationary — the right way to model
daily returns.
"""

import numpy as np
import pandas as pd

RETURN_PERIODS = [1, 2, 3, 5, 10]   # multi-day returns (memory in the series)
MA_WINDOWS = [5, 10, 20]            # moving-average windows
VOL_WINDOWS = [5, 10]               # volatility windows (std of daily returns)
RSI_PERIOD = 14

FEATURE_COLUMNS = (
    [f"return_{p}d" for p in RETURN_PERIODS]
    + [f"close_ma{w}_gap" for w in MA_WINDOWS]
    + ["ma5_ma20_gap"]
    + [f"volatility_{w}d" for w in VOL_WINDOWS]
    + [f"rsi_{RSI_PERIOD}"]
    + ["volume_ratio_5d"]
)


def relative_strength_index(close: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """Simple (Cutler-style) RSI based on rolling means of gains/losses."""
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(period).mean()
    loss = (-delta.clip(upper=0.0)).rolling(period).mean()
    rs = gain / loss
    return 100.0 - (100.0 / (1.0 + rs))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer features from a daily OHLCV frame indexed by date.

    Row *t* describes what is knowable at the close of day *t*.
    ``target_next_return`` on row *t* is the return from day *t* to day
    *t+1* — exactly what the model learns to predict.
    """
    out = df.copy()
    close = out["Close"]

    for p in RETURN_PERIODS:
        out[f"return_{p}d"] = close.pct_change(p)

    for w in MA_WINDOWS:
        out[f"close_ma{w}_gap"] = close / close.rolling(w).mean() - 1.0

    out["ma5_ma20_gap"] = close.rolling(5).mean() / close.rolling(20).mean() - 1.0

    daily_return = close.pct_change()
    for w in VOL_WINDOWS:
        out[f"volatility_{w}d"] = daily_return.rolling(w).std()

    out[f"rsi_{RSI_PERIOD}"] = relative_strength_index(close)

    out["volume_ratio_5d"] = out["Volume"] / out["Volume"].rolling(5).mean()

    # Target: next trading day's return (row t -> close_t+1 vs close_t).
    out["target_next_return"] = close.pct_change().shift(-1)

    # Rolling ratios can produce inf on degenerate rows; make those droppable.
    return out.replace([np.inf, -np.inf], np.nan)


def latest_feature_vector(df: pd.DataFrame) -> tuple[np.ndarray, pd.Timestamp]:
    """Feature vector for the most recent complete row — what the app sends
    to the model for inference.

    Returns ``(vector, as_of_date)`` where ``vector`` is float32 in the
    exact ``FEATURE_COLUMNS`` order the model was trained on.
    """
    feats = build_features(df).dropna(subset=FEATURE_COLUMNS)
    row = feats.iloc[-1]
    return row[FEATURE_COLUMNS].to_numpy(dtype=np.float32), row.name
