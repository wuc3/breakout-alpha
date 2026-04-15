"""
metrics.py
----------
Performance metrics: IC, ICIR, backtest stats, turnover.
"""

import numpy as np
import pandas as pd
from scipy import stats


# ── Information Coefficient ──────────────────────────────────────────────────
def daily_ic(
    df: pd.DataFrame,
    signal_col: str,
    fwd_col: str,
    method: str = "spearman",
) -> pd.Series:
    """
    Cross-sectional rank IC per day.

    Returns a pd.Series indexed by date.
    """
    def _ic(grp):
        sub = grp[[signal_col, fwd_col]].dropna()
        if len(sub) < 10:
            return np.nan
        if method == "spearman":
            r, _ = stats.spearmanr(sub[signal_col], sub[fwd_col])
        else:
            r = sub[signal_col].corr(sub[fwd_col])
        return r

    return df.groupby("date").apply(_ic).rename("IC")


def ic_summary(ic_series: pd.Series) -> dict:
    """Return dict of IC stats."""
    ic = ic_series.dropna()
    icir = ic.mean() / ic.std() if ic.std() > 1e-8 else np.nan
    t_stat, p_val = stats.ttest_1samp(ic, 0)
    return {
        "IC Mean": round(ic.mean(), 4),
        "IC Std": round(ic.std(), 4),
        "ICIR": round(icir, 4),
        "IC > 0 (%)": round((ic > 0).mean() * 100, 1),
        "t-stat": round(t_stat, 3),
        "p-value": round(p_val, 4),
        "N (days)": len(ic),
    }


# ── Backtest metrics ─────────────────────────────────────────────────────────
def backtest_metrics(
    returns: pd.Series,
    trading_days: int = 252,
    label: str = "",
) -> dict:
    """
    Compute annualised return, vol, Sharpe, max drawdown, t-stat
    from a daily P&L series.
    """
    r = returns.dropna()
    ann_ret = r.mean() * trading_days
    ann_vol = r.std() * np.sqrt(trading_days)
    sharpe = ann_ret / ann_vol if ann_vol > 1e-8 else np.nan

    # Max drawdown
    cum = (1 + r).cumprod()
    roll_max = cum.cummax()
    dd = (cum - roll_max) / roll_max
    mdd = dd.min()

    # t-stat on daily returns
    t_stat, p_val = stats.ttest_1samp(r, 0)

    return {
        "Label": label,
        "Ann. Return (%)": round(ann_ret * 100, 2),
        "Ann. Vol (%)": round(ann_vol * 100, 2),
        "Sharpe Ratio": round(sharpe, 3),
        "Max Drawdown (%)": round(mdd * 100, 2),
        "t-stat": round(t_stat, 3),
        "p-value": round(p_val, 4),
        "N (days)": len(r),
    }


# ── Turnover ─────────────────────────────────────────────────────────────────
def portfolio_turnover(weights: pd.DataFrame) -> pd.Series:
    """
    weights: DataFrame indexed by date, columns = tickers, values = portfolio weight.
    Returns daily one-way turnover series.
    """
    diff = weights.diff().abs().sum(axis=1) / 2
    return diff.rename("turnover")
