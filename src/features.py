"""
features.py
-----------
Rolling feature construction for the breakout alpha project.
All features are computed in-sample per ticker using only past data (no look-ahead).
"""

import numpy as np
import pandas as pd


LOOKBACK = 20  # default rolling window


def rolling_high_low(df: pd.DataFrame, window: int = LOOKBACK) -> pd.DataFrame:
    """
    Compute rolling (window)-day high and low using *past* prices only.
    Uses shift(1) so today's price is excluded from the window.
    """
    df = df.copy().sort_values(["ticker", "date"])
    grp = df.groupby("ticker")["adj_close"]

    # shift(1) ensures we use yesterday's close as the most recent observation
    df[f"roll_high_{window}"] = (
        grp.transform(lambda s: s.shift(1).rolling(window).max())
    )
    df[f"roll_low_{window}"] = (
        grp.transform(lambda s: s.shift(1).rolling(window).min())
    )
    return df


def range_position(df: pd.DataFrame, window: int = LOOKBACK) -> pd.DataFrame:
    """
    Signal 1: Breakout only — where today's price sits within past (window)-day range.

        range_pos = (P_t - L_{t-1}^{window}) / (H_{t-1}^{window} - L_{t-1}^{window})

    Values near 1 → price near / above upper bound (bullish breakout)
    Values near 0 → price near lower bound (bearish)
    """
    col_h = f"roll_high_{window}"
    col_l = f"roll_low_{window}"
    if col_h not in df.columns or col_l not in df.columns:
        df = rolling_high_low(df, window)

    denom = df[col_h] - df[col_l]
    df[f"range_pos_{window}"] = np.where(
        denom > 1e-8,
        (df["adj_close"] - df[col_l]) / denom,
        np.nan,
    )
    return df


def volume_ratio(df: pd.DataFrame, window: int = LOOKBACK) -> pd.DataFrame:
    """
    Rolling average volume ratio: today's volume vs. past (window)-day average.

        vol_ratio = Volume_t / AvgVolume_{t-window:t-1}

    Clipped to [0.2, 5] to prevent extreme values from dominating.
    """
    df = df.copy()
    avg_vol = df.groupby("ticker")["volume"].transform(
        lambda s: s.shift(1).rolling(window).mean()
    )
    raw_ratio = df["volume"] / avg_vol
    df[f"vol_ratio_{window}"] = raw_ratio.clip(lower=0.2, upper=5.0)
    return df


def rolling_volatility(df: pd.DataFrame, window: int = LOOKBACK) -> pd.DataFrame:
    """
    Rolling realised volatility: std of past (window)-day log returns.
    """
    df = df.copy()
    df[f"volatility_{window}"] = df.groupby("ticker")["ret"].transform(
        lambda s: s.shift(1).rolling(window).std()
    )
    return df


def build_all_features(df: pd.DataFrame, window: int = LOOKBACK) -> pd.DataFrame:
    """Convenience wrapper: compute all features in one call."""
    df = rolling_high_low(df, window)
    df = range_position(df, window)
    df = volume_ratio(df, window)
    df = rolling_volatility(df, window)
    return df
