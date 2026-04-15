"""
preprocessing.py
----------------
Clean raw OHLCV data and apply universe filters.
"""

import numpy as np
import pandas as pd


def clean_prices(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic cleaning steps:
      1. Drop duplicates (ticker, date)
      2. Sort by ticker, date
      3. Remove rows with non-positive price or volume
      4. Forward-fill small gaps (≤5 days) within each ticker
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # 1. Deduplicate
    before = len(df)
    df = df.drop_duplicates(subset=["ticker", "date"])
    print(f"[clean] Dropped {before - len(df):,} duplicate rows")

    # 2. Sort
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    # 3. Remove non-positive prices / volume
    price_mask = (df["adj_close"] > 0) & (df["close"] > 0) & (df["volume"] > 0)
    df = df[price_mask].copy()

    # 4. Forward-fill small gaps per ticker (max 5 days)
    df = df.set_index(["ticker", "date"])
    df = df.groupby(level="ticker", group_keys=False).apply(
        lambda g: g.ffill(limit=5)
    )
    df = df.reset_index()

    return df


def filter_universe(
    df: pd.DataFrame,
    min_price: float = 5.0,
    min_avg_volume: float = 500_000,
    min_trading_days: int = 252,
) -> pd.DataFrame:
    """
    Universe filters:
      - adj_close >= min_price  (exclude penny stocks)
      - avg daily volume >= min_avg_volume  (liquidity)
      - ticker must have >= min_trading_days observations  (survivorship)
    """
    # Price filter
    df = df[df["adj_close"] >= min_price].copy()

    # Volume filter (per ticker median)
    med_vol = df.groupby("ticker")["volume"].median()
    liquid_tickers = med_vol[med_vol >= min_avg_volume].index
    df = df[df["ticker"].isin(liquid_tickers)].copy()

    # Minimum history filter
    counts = df.groupby("ticker")["date"].count()
    long_tickers = counts[counts >= min_trading_days].index
    df = df[df["ticker"].isin(long_tickers)].copy()

    print(
        f"[filter] Universe after filters: {df['ticker'].nunique()} tickers, "
        f"{len(df):,} rows"
    )
    return df.reset_index(drop=True)


def compute_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Add daily log return column (using adj_close)."""
    df = df.copy().sort_values(["ticker", "date"])
    df["ret"] = df.groupby("ticker")["adj_close"].transform(
        lambda s: np.log(s / s.shift(1))
    )
    return df
