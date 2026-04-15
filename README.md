# Breakout Alpha — Cross-Sectional Mean-Reversion Research

> Systematising the price-breakout intuition across S&P 500 stocks: a complete alpha research pipeline from raw data to robustness checks.

---

## Overview

This project investigates the short-term predictive power of **price-breakout signals** in cross-sectional equity returns. Using daily S&P 500 data from 2018–2024, we construct three versions of a range-position signal and evaluate each through IC analysis, decile portfolios, long-short backtests, and robustness checks.

**Key finding:** The breakout signal exhibits significant **mean-reversion** behaviour at the 5-day horizon — stocks near the top of their 20-day range subsequently *underperform*, while stocks near the bottom *outperform*. The long-short strategy (long low range_pos, short high range_pos) produces a Sharpe ratio of **0.78** with a t-stat of **2.06** (p = 0.04).

| Signal | Definition | Intuition |
|--------|-----------|-----------|
| **Signal 1** — Breakout Only | Price position within 20-day high-low range | Baseline range position |
| **Signal 2** — + Volume Confirm | Signal 1 × volume ratio (clipped) | Higher volume = more reliable signal |
| **Signal 3** — + Volatility Filter | Signal 1, masked when volatility is elevated | Filter false signals in chaotic regimes |

**Universe:** S&P 500 constituents · **Frequency:** Daily · **Period:** 2018–2024 · **~450 stocks/day**

---

## Research Pipeline

![pipeline](outputs/figures/readme_pipeline.png)

---

## Key Results

### Cumulative Long-Short Return

Equal-weight long bottom decile (low range_pos), short top decile (high range_pos), held 5 days, daily rebalanced.

![cumret](outputs/figures/readme_cumret.png)

| | Signal 1 | Signal 2 | Signal 3 |
|--|--|--|--|
| **Ann. Return** | +6.17% | +5.83% | +2.70% |
| **Sharpe Ratio** | **0.784** | **0.763** | 0.407 |
| **Max Drawdown** | -64.0% | -66.7% | -61.4% |
| **t-stat** | **2.06** | **2.00** | 1.03 |
| **p-value** | 0.040 | 0.046 | 0.303 |

Signals 1 and 2 are statistically significant (p < 0.05). Signal 3's volatility filter reduces the sample too aggressively, losing statistical power.

### IC Time-Series (Signal 1, 5-day horizon)

IC Mean = **−0.011**, t-stat = **−2.62** — the negative IC confirms mean-reversion: high range_pos predicts lower forward returns.

![ic](outputs/figures/readme_ic.png)

### Decile Return Spread

Returns decrease monotonically from D1 (low range_pos) to D10 (high range_pos), confirming the mean-reversion pattern. The strategy longs D1 and shorts D10.

![decile](outputs/figures/readme_decile.png)

### Robustness: Lookback × Holding Period

Sharpe ratios are positive across **all 6 parameter combinations**, indicating the result is not an artefact of a single parameter choice.

![heatmap](outputs/figures/readme_heatmap.png)

| Lookback \ Holding | 3-day | 5-day |
|---|---|---|
| **10 days** | 0.81 | 0.93 |
| **20 days** | 0.66 | 0.78 |
| **60 days** | 0.83 | 0.94 |

---

## Signal Definitions

### Signal 1 — Range Position (Breakout Only)

$$\text{range\_pos}_{i,t} = \frac{P_{i,t} - L_{i,t-1}^{(20)}}{H_{i,t-1}^{(20)} - L_{i,t-1}^{(20)}}$$

where $H$ and $L$ are the rolling 20-day high and low computed over the **past** window only (no look-ahead). Values near 0 indicate the price is near the lower bound of its recent range.

### Signal 2 — Volume-Confirmed Signal

$$\text{signal2}_{i,t} = \text{range\_pos}_{i,t} \times \text{clip}\!\left(\frac{V_{i,t}}{\bar{V}_{i,t-20:t-1}},\ 0.2,\ 5\right)$$

Volume ratio clipped to [0.2, 5] to prevent extreme values from dominating.

### Signal 3 — Volatility-Filtered Signal

$$\text{signal3}_{i,t} = \begin{cases} \text{range\_pos}_{i,t} & \text{if } \sigma_{i,t} \leq \tilde{\sigma}_i \\ \text{NaN} & \text{otherwise} \end{cases}$$

where $\sigma_{i,t} = \text{std}(r_{i,t-20:t-1})$ and $\tilde{\sigma}_i$ is the stock's sample-median volatility. Only trades when the regime is relatively calm.

---

## Strategy Logic

The data reveals that at the **5-day horizon**, the breakout signal exhibits **mean-reversion** rather than momentum: stocks near the top of their 20-day range subsequently underperform, and stocks near the bottom outperform. This is consistent with well-documented short-term reversal effects in equity markets (see Jegadeesh 1990, Lehmann 1990).

The long-short strategy is therefore constructed as:
- **Long:** bottom decile (D1) — low range_pos stocks
- **Short:** top decile (D10) — high range_pos stocks

---

## Transaction Cost Analysis

| Cost Scenario | Signal 1 Sharpe | Signal 2 Sharpe | Signal 3 Sharpe |
|---|---|---|---|
| **0 bps** | 0.784 | 0.763 | 0.407 |
| **10 bps** | −0.496 | −0.556 | −1.109 |
| **20 bps** | −1.775 | −1.874 | −2.625 |

The strategy is sensitive to transaction costs — positive at 0 bps but negative at 10 bps. This reflects the daily rebalancing frequency. In practice, reducing turnover (e.g. holding 10–20 days) would be the natural next step.

---

## Sub-Period Analysis

| | Pre-COVID (2018–19) | COVID Era (2020–21) | Post-COVID (2022–24) |
|--|--|--|--|
| **Signal 1** | **2.36** | **1.03** | −0.12 |
| **Signal 2** | **2.50** | **1.09** | −0.28 |
| **Signal 3** | **1.08** | 0.02 | 0.33 |

Mean-reversion is strongest in pre-COVID and COVID periods. The strategy struggles post-2022, consistent with the higher-rate, trend-driven market environment.

---

## Evaluation Framework

| Stage | What we measure |
|-------|----------------|
| **Signal Testing** | IC Mean, IC Std, ICIR, t-stat |
| **Decile Analysis** | Mean return by decile, top-bottom spread, monotonicity |
| **Backtest** | Ann. return, Sharpe ratio, max drawdown, t-stat |
| **Cost Analysis** | Results at 0 / 10 / 20 bps one-way cost |
| **Robustness** | Lookback {10, 20, 60} × holding {3, 5} days, sub-period analysis |

---

## Project Structure

```
breakout_alpha/
├── notebooks/
│   ├── 01_data_cleaning.ipynb          # Data download, cleaning, universe filter
│   ├── 02_feature_engineering.ipynb    # Signal construction, distributions, correlation
│   ├── 03_signal_testing.ipynb         # IC analysis, decile returns
│   ├── 04_backtest_evaluation.ipynb    # Long-short backtest, cost scenarios
│   └── 05_robustness_checks.ipynb      # Parameter sensitivity, sub-period analysis
├── src/
│   ├── data_loader.py      # yfinance download + caching
│   ├── preprocessing.py    # Cleaning, universe filters, returns
│   ├── features.py         # Rolling features (range position, vol ratio, volatility)
│   ├── signals.py          # Signal construction + forward returns + normalisation
│   ├── backtest.py         # Decile assignment, long-short engine
│   ├── metrics.py          # IC, ICIR, Sharpe, MDD, t-stat
│   └── plots.py            # Reusable figure functions
├── outputs/
│   ├── figures/            # All generated charts
│   └── tables/             # CSV metric tables
├── data/                   # Cached parquet files (gitignored)
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
# 1. Clone
git clone https://github.com/<your-username>/breakout_alpha.git
cd breakout_alpha

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run notebooks in order
jupyter notebook notebooks/01_data_cleaning.ipynb
```

> **Note:** The first run of `01_data_cleaning.ipynb` downloads ~500 tickers from yfinance (~3–5 min) and caches them locally. All subsequent runs load from `data/raw_prices.parquet`.

---

## Design Notes

**Why mean-reversion and not momentum?**
The data speaks: IC Mean = −0.011 (t-stat −2.6) at the 5-day horizon. Short-term reversal is well-documented in the academic literature and economically intuitive — prices that have run up to the top of their range attract selling pressure as traders take profits. We follow the data rather than the original hypothesis.

**Why only 3 signals?**
One core hypothesis (range position) with two natural extensions (volume, volatility) keeps the narrative clean and demonstrates research discipline rather than feature proliferation.

**Forward return construction:**

$$y_{i,t}^{(h)} = \frac{P_{i,t+h} - P_{i,t+1}}{P_{i,t+1}}$$

Entry at $t+1$ (next open) prevents look-ahead bias from same-day signal-to-return contamination.

---

## Skills Demonstrated

- Multi-stock historical data processing (cleaning, corporate action adjustment, liquidity filters)
- Feature engineering with strict no-look-ahead rolling windows
- Cross-sectional alpha signal construction and IC analysis
- Decile portfolio construction and monotonicity testing
- Long-short backtesting with transaction cost modelling
- Robustness checks (parameter sensitivity, regime analysis)
- Empirical hypothesis testing — adapting conclusions to what the data shows
