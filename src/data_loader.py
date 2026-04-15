"""
data_loader.py
--------------
Download and cache S&P 500 daily OHLCV data via yfinance.
"""

import os
import time
import warnings
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ── S&P 500 tickers from Wikipedia ──────────────────────────────────────────
def get_sp500_tickers() -> list[str]:
    """Scrape current S&P 500 constituent list from Wikipedia."""
    import requests
    from io import StringIO
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0 (compatible; research-bot/1.0)"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    tables = pd.read_html(StringIO(resp.text))
    df = tables[0]
    tickers = df["Symbol"].str.replace(".", "-", regex=False).tolist()
    return sorted(tickers)


# ── Download raw price data ──────────────────────────────────────────────────
def download_prices(
    tickers: list[str],
    start: str = "2018-01-01",
    end: str = "2024-12-31",
    cache_path: str = "../data/raw_prices.parquet",
    batch_size: int = 50,
    sleep_sec: float = 1.0,
) -> pd.DataFrame:
    """
    Download adjusted close + OHLCV for all tickers in batches.
    Saves a flat long-format DataFrame to cache_path.

    Returns
    -------
    pd.DataFrame with columns: [date, ticker, open, high, low, close, volume, adj_close]
    """
    if os.path.exists(cache_path):
        print(f"[data_loader] Loading cached data from {cache_path}")
        return pd.read_parquet(cache_path)

    all_frames = []
    batches = [tickers[i : i + batch_size] for i in range(0, len(tickers), batch_size)]

    for idx, batch in enumerate(batches):
        print(f"[data_loader] Downloading batch {idx+1}/{len(batches)} ({len(batch)} tickers)…")
        try:
            raw = yf.download(
                batch,
                start=start,
                end=end,
                auto_adjust=False,
                progress=False,
                threads=True,
            )
        except Exception as e:
            print(f"  [WARN] Batch {idx+1} failed: {e}")
            time.sleep(sleep_sec * 3)
            continue

        # Flatten multi-level columns → long format
        raw.columns.names = ["field", "ticker"]
        long = raw.stack(level="ticker", future_stack=True).reset_index()
        long.columns = [c.lower() for c in long.columns]
        long = long.rename(columns={"date": "date", "adj close": "adj_close"})
        all_frames.append(long)
        time.sleep(sleep_sec)

    if not all_frames:
        raise RuntimeError("No data downloaded — check your internet connection.")

    df = pd.concat(all_frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    df.to_parquet(cache_path, index=False)
    print(f"[data_loader] Saved {len(df):,} rows → {cache_path}")
    return df
