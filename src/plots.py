"""
plots.py
--------
Reusable plotting functions for the breakout alpha project.
All functions return (fig, ax) and save to outputs/figures/ if save_path given.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── Style defaults ────────────────────────────────────────────────────────────
PALETTE = ["#2563EB", "#16A34A", "#DC2626", "#9333EA", "#EA580C"]
GRID_KW = dict(alpha=0.3, linestyle="--", linewidth=0.6)
SAVE_DPI = 150


def _savefig(fig, path):
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, dpi=SAVE_DPI, bbox_inches="tight")
        print(f"[plots] Saved → {path}")


# ── IC time-series ────────────────────────────────────────────────────────────
def plot_ic_series(
    ic: pd.Series,
    title: str = "Daily Cross-Sectional IC",
    save_path: str | None = None,
    rolling_window: int = 63,
):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(ic.index, ic.values, color=PALETTE[0], alpha=0.4, width=1, label="Daily IC")
    ax.plot(
        ic.index,
        ic.rolling(rolling_window).mean(),
        color=PALETTE[0],
        linewidth=1.5,
        label=f"{rolling_window}d rolling mean",
    )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axhline(ic.mean(), color=PALETTE[2], linewidth=1.2, linestyle="--",
               label=f"Mean = {ic.mean():.4f}")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Spearman IC")
    ax.legend(fontsize=9)
    ax.grid(**GRID_KW)
    fig.tight_layout()
    _savefig(fig, save_path)
    return fig, ax


# ── Decile return bar chart ───────────────────────────────────────────────────
def plot_decile_returns(
    decile_ret: pd.Series,
    title: str = "Mean Return by Decile",
    fwd_label: str = "5-day Fwd Return (%)",
    save_path: str | None = None,
):
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = [PALETTE[2] if v < 0 else PALETTE[1] for v in decile_ret.values]
    bars = ax.bar(decile_ret.index.astype(int), decile_ret.values, color=colors,
                  edgecolor="white", linewidth=0.5)
    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(decile_ret.index.astype(int))
    ax.set_xlabel("Decile (1 = lowest signal, 10 = highest signal)", fontsize=10)
    ax.set_ylabel(fwd_label, fontsize=10)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.grid(axis="y", **GRID_KW)
    fig.tight_layout()
    _savefig(fig, save_path)
    return fig, ax


# ── Cumulative return curve ───────────────────────────────────────────────────
def plot_cumulative_returns(
    series_dict: dict[str, pd.Series],
    title: str = "Cumulative Long-Short Return",
    save_path: str | None = None,
):
    """
    series_dict: {label: daily_return_series}
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, (label, ret) in enumerate(series_dict.items()):
        cum = (1 + ret.fillna(0)).cumprod() - 1
        ax.plot(cum.index, cum.values * 100, label=label,
                color=PALETTE[i % len(PALETTE)], linewidth=1.6)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return (%)")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.legend(fontsize=10)
    ax.grid(**GRID_KW)
    fig.tight_layout()
    _savefig(fig, save_path)
    return fig, ax


# ── Signal example for a single stock ────────────────────────────────────────
def plot_signal_example(
    df_ticker: pd.DataFrame,
    ticker: str,
    signal_col: str = "signal1",
    save_path: str | None = None,
):
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    ax1 = axes[0]
    ax1.plot(df_ticker["date"], df_ticker["adj_close"],
             color=PALETTE[0], linewidth=1.2, label="Adj Close")
    ax1.set_ylabel("Price (USD)")
    ax1.set_title(f"{ticker} — Price & {signal_col}", fontsize=12, fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.grid(**GRID_KW)

    ax2 = axes[1]
    ax2.plot(df_ticker["date"], df_ticker[signal_col],
             color=PALETTE[3], linewidth=1.0)
    ax2.axhline(0.5, color="grey", linewidth=0.8, linestyle="--")
    ax2.set_ylabel("Signal Value")
    ax2.set_xlabel("Date")
    ax2.set_ylim(-0.1, 1.1) if "signal1" in signal_col else None
    ax2.grid(**GRID_KW)

    fig.tight_layout()
    _savefig(fig, save_path)
    return fig, axes


# ── Robustness heatmap ────────────────────────────────────────────────────────
def plot_robustness_heatmap(
    result_df: pd.DataFrame,
    metric: str = "Sharpe Ratio",
    title: str = "Sharpe Ratio — Lookback × Holding Period",
    save_path: str | None = None,
):
    """
    result_df: index = lookback periods, columns = holding periods, values = metric
    """
    import matplotlib.colors as mcolors
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(result_df.values.astype(float), aspect="auto",
                   cmap="RdYlGn", vmin=result_df.values.min(),
                   vmax=result_df.values.max())
    ax.set_xticks(range(len(result_df.columns)))
    ax.set_xticklabels([f"{c}d" for c in result_df.columns])
    ax.set_yticks(range(len(result_df.index)))
    ax.set_yticklabels([f"{r}d" for r in result_df.index])
    ax.set_xlabel("Holding Period")
    ax.set_ylabel("Lookback Window")
    ax.set_title(title, fontsize=12, fontweight="bold")
    for i in range(len(result_df.index)):
        for j in range(len(result_df.columns)):
            ax.text(j, i, f"{result_df.values[i, j]:.2f}",
                    ha="center", va="center", fontsize=10, color="black")
    plt.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    _savefig(fig, save_path)
    return fig, ax


# ── IC comparison bar chart for 3 signals ────────────────────────────────────
def plot_ic_comparison(
    ic_summaries: dict[str, dict],
    save_path: str | None = None,
):
    """
    ic_summaries: {signal_name: ic_summary_dict}
    """
    labels = list(ic_summaries.keys())
    ic_means = [ic_summaries[k]["IC Mean"] for k in labels]
    icirs = [ic_summaries[k]["ICIR"] for k in labels]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - width / 2, ic_means, width, label="IC Mean",
                   color=PALETTE[0], alpha=0.85)
    bars2 = ax.bar(x + width / 2, icirs, width, label="ICIR",
                   color=PALETTE[1], alpha=0.85)
    ax.bar_label(bars1, fmt="%.4f", fontsize=9, padding=3)
    ax.bar_label(bars2, fmt="%.3f", fontsize=9, padding=3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("IC Mean & ICIR by Signal", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", **GRID_KW)
    fig.tight_layout()
    _savefig(fig, save_path)
    return fig, ax
