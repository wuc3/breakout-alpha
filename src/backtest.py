"""
backtest.py
-----------
Long-short decile backtest engine.
"""

import numpy as np
import pandas as pd


def assign_deciles(
    df: pd.DataFrame,
    signal_col: str,
    n_groups: int = 10,
) -> pd.DataFrame:
    """
    Cross-sectionally rank and assign decile labels (1 = lowest, 10 = highest)
    for each date. Ties are broken by average rank.
    """
    df = df.copy()

    def _decile(grp):
        s = grp[signal_col]
        valid_mask = s.notna()
        valid = s[valid_mask]
        if len(valid) < n_groups * 2:
            return pd.Series(np.nan, index=grp.index)
        # Rank only valid values, then qcut — avoids NaN contaminating rank order
        ranked = valid.rank(method="average")
        deciles = pd.qcut(ranked, q=n_groups, labels=False, duplicates="drop") + 1
        result = pd.Series(np.nan, index=grp.index)
        result[valid_mask] = deciles.values
        return result

    df[f"{signal_col}_decile"] = df.groupby("date", group_keys=False).apply(_decile)
    return df


def long_short_returns(
    df: pd.DataFrame,
    signal_col: str,
    fwd_col: str,
    holding: int = 5,
    cost_bps: float = 0.0,
    n_groups: int = 10,
) -> pd.DataFrame:
    """
    Simulate an equal-weight long-short portfolio:
      - Long: top decile (decile = 10)
      - Short: bottom decile (decile = 1)

    Returns a DataFrame with columns:
      [date, long_ret, short_ret, ls_ret, long_n, short_n]

    Parameters
    ----------
    cost_bps : one-way transaction cost in basis points
               Applied once at entry per holding period.
               Round-trip = 2 × cost_bps / 10_000.
    """
    df = assign_deciles(df, signal_col, n_groups)
    decile_col = f"{signal_col}_decile"

    rows = []
    for date, grp in df.groupby("date"):
        long_leg = grp[grp[decile_col] == 1][fwd_col].dropna()
        short_leg = grp[grp[decile_col] == n_groups][fwd_col].dropna()

        if len(long_leg) == 0 or len(short_leg) == 0:
            continue

        long_ret = long_leg.mean()
        short_ret = short_leg.mean()

        # Cost: 2× one-way cost (round-trip), amortised over holding days
        cost = 2 * cost_bps / 10_000
        ls_ret = (long_ret - short_ret) / holding - cost

        rows.append(
            {
                "date": date,
                "long_ret": long_ret,
                "short_ret": short_ret,
                "ls_ret": ls_ret,
                "long_n": len(long_leg),
                "short_n": len(short_leg),
            }
        )

    result = pd.DataFrame(rows).set_index("date").sort_index()
    return result


def decile_mean_returns(
    df: pd.DataFrame,
    signal_col: str,
    fwd_col: str,
    n_groups: int = 10,
) -> pd.Series:
    """
    Return the time-series average return for each decile portfolio.
    Useful for decile bar charts.
    """
    df = assign_deciles(df, signal_col, n_groups)
    decile_col = f"{signal_col}_decile"
    return (
        df.groupby(decile_col)[fwd_col]
        .mean()
        .rename("avg_return")
        .mul(100)  # express as percent
    )
