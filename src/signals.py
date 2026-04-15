"""
signals.py
----------
Construct the three breakout signals and forward returns.
"""

import numpy as np
import pandas as pd

from features import build_all_features


# ── Forward return targets ───────────────────────────────────────────────────
def add_forward_returns(
    df: pd.DataFrame, horizons: list[int] = [3, 5]
) -> pd.DataFrame:
    """
    Forward return starting from t+1 (to avoid look-ahead):

        y_{i,t}^{(h)} = (P_{i,t+h} - P_{i,t+1}) / P_{i,t+1}

    Uses adj_close.
    """
    df = df.copy().sort_values(["ticker", "date"])
    for h in horizons:
        fwd = df.groupby("ticker")["adj_close"].transform(
            lambda s: (s.shift(-h) - s.shift(-1)) / s.shift(-1)
        )
        df[f"fwd_ret_{h}d"] = fwd
    return df


# ── Signal construction ──────────────────────────────────────────────────────
def build_signals(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """
    Build all three signals.

    Signal 1 — Breakout only:
        signal1 = range_pos

    Signal 2 — Breakout × Volume confirmation:
        signal2 = range_pos × vol_ratio  (vol_ratio clipped [0.2, 5])

    Signal 3 — Breakout with volatility filter:
        signal3 = range_pos  if volatility <= ticker's sample median volatility
        signal3 = NaN        otherwise
    """
    df = build_all_features(df, window)

    rp = f"range_pos_{window}"
    vr = f"vol_ratio_{window}"
    vo = f"volatility_{window}"

    # Signal 1
    df["signal1"] = df[rp]

    # Signal 2
    df["signal2"] = df[rp] * df[vr]

    # Signal 3: compute per-ticker volatility median, then filter
    med_vol = df.groupby("ticker")[vo].transform("median")
    df["signal3"] = np.where(df[vo] <= med_vol, df[rp], np.nan)

    return df


# ── Cross-sectional winsorisation / z-score ──────────────────────────────────
def cs_winsorize(series: pd.Series, q: float = 0.01) -> pd.Series:
    """Winsorise at q and 1-q per cross-section."""
    lo = series.quantile(q)
    hi = series.quantile(1 - q)
    return series.clip(lo, hi)


def cs_zscore(series: pd.Series) -> pd.Series:
    """Cross-sectional z-score (mean 0, std 1)."""
    mu, sigma = series.mean(), series.std()
    return (series - mu) / sigma if sigma > 1e-8 else series * 0


def normalise_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each date, apply cross-sectional winsorisation then z-score to each signal.
    Normalised signals are stored in signal1_norm, signal2_norm, signal3_norm.
    """
    df = df.copy()
    for sig in ["signal1", "signal2", "signal3"]:
        normed = (
            df.groupby("date")[sig]
            .transform(lambda s: cs_zscore(cs_winsorize(s)))
        )
        df[f"{sig}_norm"] = normed
    return df
