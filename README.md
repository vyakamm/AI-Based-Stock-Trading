# AI-Based Stock Trading Strategy

[![CI](https://github.com/vyakamm/AI-Based-Stock-Trading/actions/workflows/ci.yml/badge.svg)](https://github.com/vyakamm/AI-Based-Stock-Trading/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Tests](https://img.shields.io/badge/tests-67%20passed-brightgreen)](#development)

A research framework that trains deep learning and machine learning models to
predict the next-day price change of a stock, and evaluates the resulting
trading strategies with a risk-managed, event-driven backtester.

The project ships with pre-trained models for **AMZN** (2022-2026 daily data),
a reproducible benchmark of **7 strategies**, and a CLI to backtest, train and
optimize your own.

<!-- BENCHMARK-HERO:START -->

![AMZN strategy comparison](outputs/AMZN/AMZN_equity_comparison.png)

<!-- BENCHMARK-HERO:END -->

> **Disclaimer** — This project is for **educational and research purposes
> only**. Nothing in this repository is financial advice. Backtest results are
> computed on historical data with simplifying assumptions (fixed position
> size, idealized fills) and **do not guarantee future returns**. Trade at your
> own risk.

---

## Features

- **7 pluggable strategies**, all sharing the same `generate_signal()` interface:
  deep learning (stacked **LSTM**), classical ML (**Random Forest**, **XGBoost**,
  **SVM**, **KNN**) and technical indicators (**MA crossover**, **RSI**).
- **Event-driven backtester** with long/short positions, stop-loss risk
  management, proportional + minimum transaction costs, and mark-to-market
  equity tracking.
- **20+ performance metrics**: Sharpe, Sortino, Calmar, recovery factor, max
  drawdown, win rate, profit factor, payoff ratio, VaR (daily/monthly), risk
  of ruin, monthly heatmap, trade streaks...
- **Optuna hyperparameter optimization** with automatic persistence of the
  best parameters (XML) and models (`.h5` / `.pkl`).
- **One-command CLI** (`dl-trading backtest / train / optimize`) and a clean
  Python API.
- **Reproducible**: version-constrained dependencies, deterministic seeds,
  67 unit tests, GitHub Actions CI.

## Quickstart

```bash
git clone https://github.com/vyakamm/AI-Based-Stock-Trading.git
cd AI-Based-Stock-Trading

python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

# Backtest the pre-trained LSTM on the out-of-sample window
dl-trading backtest --symbol AMZN --strategy lstm
```

That single command loads the shipped model, replays the strategy on the
out-of-sample period, prints a full report and saves charts + metrics under
`outputs/`.

### Programmatic API

```python
from dl_trading.pipeline import build_strategy, load_or_default_hyperparams
from dl_trading.backtesting.backtester import Backtester, BacktesterParameters
from dl_trading.data.loader import download_and_split_data

train_data, test_data = download_and_split_data("AMZN", local_path="data/AMZN.csv")
hyperparams = load_or_default_hyperparams("AMZN", "lstm", artifacts_dir="artifacts")

strategy = build_strategy("lstm", "AMZN", hyperparams, artifacts_dir="artifacts")
backtester = Backtester(BacktesterParameters(stop_loss=hyperparams["stop_loss"],
                                             past_history=hyperparams["past_history"]))
results = backtester.run_backtest(test_data, strategy)
print(results.metrics["total_return_pct"], results.metrics["sharpe_ratio"])
```

A complete runnable example lives in [`examples/quickstart.py`](examples/quickstart.py).

## CLI reference

| Command | Purpose | Key options |
|---|---|---|
| `dl-trading backtest` | Replay a strategy and print a report | `--strategy`, `--symbol`, `--use-yfinance`, `--data`, `--output-json`, `--no-plots` |
| `dl-trading train` | Fit a model and persist it | `--strategy`, `--past-history`, `--epochs`, `--n-estimators`, ... |
| `dl-trading optimize` | Optuna hyperparameter search | `--strategy`, `--trials`, `--jobs`, `--seed` |

```bash
# Run on any Yahoo Finance ticker instead of the bundled AMZN data
dl-trading backtest --symbol MSFT --strategy ma --use-yfinance --start-date 2020-01-01

# Train your own LSTM (30 epochs, 60-day window)
dl-trading train --symbol AMZN --strategy lstm --past-history 60 --epochs 30

# Search the best moving-average parameters (50 Optuna trials)
dl-trading optimize --symbol AMZN --strategy ma --trials 50
```


## Out-of-sample results

<!-- BENCHMARK-TABLE:START -->

**Symbol:** AMZN

**Out-of-sample period:** 2025-12-16 to 2026-12-11

**Initial capital:** 15,000.00

**Training ratio:** 80%


| Strategy | Total return | Ann. return | Volatility | Sharpe | Max DD | Win rate | Trades |
|---|---:|---:|---:|---:|---:|---:|---:|
| LSTM | 45.72 % | 61.15 % | 16.43 % | 2.97 | -9.23 % | 67.21 % | 123 |
| Random Forest | 41.32 % | 46.60 % | 20.62 % | 1.96 | -8.35 % | 56.72 % | 135 |
| XGBoost | 8.58 % | 9.53 % | 26.53 % | 0.47 | -23.37 % | 49.38 % | 163 |
| SVM | -13.15 % | -14.44 % | 27.02 % | -0.44 | -22.44 % | 51.43 % | 140 |
| KNN | 26.61 % | 29.82 % | 24.49 % | 1.18 | -15.83 % | 50.65 % | 154 |
| MA crossover | -17.50 % | -19.48 % | 25.62 % | -0.71 | -27.48 % | 35.29 % | 35 |
| RSI | 28.21 % | 30.89 % | 21.69 % | 1.35 | -10.44 % | 56.76 % | 75 |
| Buy & Hold | 9.94 % | 10.07 % | 26.51 % | 0.49 | — | — | 1 |


Full metrics: [`results.json`](outputs/AMZN/results.json) | [`metrics_summary.csv`](outputs/AMZN/metrics_summary.csv)

<!-- BENCHMARK-TABLE:END -->

<!-- BENCHMARK-INSIGHTS:START -->

### What We Learn from These Numbers

- **Benchmark symbol:** AMZN. Results are specific to this asset and evaluation period.
- **Best-performing strategy:** LSTM (45.72%). This ranking applies only to the current evaluation window.
- **Worst-performing strategy:** MA crossover (-17.50%).
- **LSTM performance:** 45.72% total return.
- **LSTM risk-adjusted performance:** Sharpe ratio of 2.97. This figure should be interpreted cautiously and independently revalidated.
- **LSTM win rate:** 67.21%. A high win rate alone does not establish a profitable or robust strategy.
- **Buy & Hold benchmark:** 9.94% total return.

- **Backtesting limitations:** Historical performance does not establish a persistent trading edge. Walk-forward validation and independent out-of-sample testing are necessary.

- **Execution assumptions:** Transaction costs are modeled according to the configured assumptions. Slippage, borrowing fees and market impact should also be considered.

Full metric dictionaries: [`results.json`](outputs/AMZN/results.json) | [`metrics_summary.csv`](outputs/AMZN/metrics_summary.csv).

<!-- BENCHMARK-INSIGHTS:END -->

<!-- BENCHMARK-LSTM:START -->

![LSTM equity curve and drawdown](outputs/AMZN/AMZN_lstm_equity_curve.png)

![LSTM monthly returns heatmap](outputs/AMZN/AMZN_lstm_monthly_heatmap.png)

![LSTM PnL distribution](outputs/AMZN/AMZN_lstm_pnl_distribution.png)

<!-- BENCHMARK-LSTM:END -->

## How it works

```
 Market data (CSV / Yahoo Finance)
        │
        ▼
 ┌─────────────────────┐     features per day t-Δ…t-1:
 │  data/preprocessing │       • Open − Adj.Close  (overnight gap)
 └─────────────────────┘       • High − Low          (intraday range)
        │                      target: Adj.Close[t] − Adj.Close[t-1]
        ▼
 ┌─────────────────────┐    LSTM  (sequences, Keras)
 │  models             │    RandomForest / XGBoost / SVM / KNN (flattened, sklearn)
 └─────────────────────┘
        │  prediction > 0 → BUY, else SELL
        ▼
 ┌─────────────────────┐    long / short / flat, stop loss,
 │  backtesting engine │    transaction costs, mark-to-market
 └─────────────────────┘
        │
        ▼
 ┌─────────────────────┐    Sharpe, Sortino, Calmar, VaR, drawdown,
 │  performance        │    win rate, profit factor, monthly heatmap…
 └─────────────────────┘
```

The feature/target design is strictly causal: the model sees only data
available *before* the day whose price change it predicts. Details and the
full metric glossary are documented in
[`docs/methodology.md`](docs/methodology.md).

## Project structure

```
├── .github/workflows/ci.yml    # lint + tests on Python 3.10-3.12
├── artifacts/                  # pre-trained models + best hyperparameters (AMZN)
│   ├── models/                 #   *.h5 (LSTM), *.pkl / *.joblib (ML models)
│   └── hyperparams/            #   best_hyperparams_<SYMBOL>_<STRATEGY>.xml
├── data/AMZN.csv               # bundled example dataset (2022-01 -> 2026-12)
├── docs/
│   └── methodology.md          # features, target, backtest engine, metrics glossary
├── examples/quickstart.py      # runnable Python API example
├── outputs/                    # regenerated benchmark: results.json, metrics_summary.csv, charts
├── scripts/
│   ├── generate_report.py      # regenerates benchmark, charts and docs
│   ├── update_readme.py        # updates README/methodology from results.json
│   └── import_data.R           # optional R/quantmod data importer
├── src/dl_trading/
│   ├── backtesting/            # backtester, performance analyzer, benchmarks
│   ├── data/                   # loaders, validation, preprocessing
│   ├── models/                 # LSTM + sklearn wrappers
│   ├── optimization/           # Optuna optimizer
│   ├── strategies/             # strategy classes + registry
│   ├── cli.py                  # dl-trading entry point
│   └── pipeline.py             # train / load / build orchestration
└── tests/                      # 67 unit tests (pytest)
```

## Development

```bash
pip install -e ".[dev,tensorflow-cpu,xgboost]"
ruff check src tests scripts          # lint
ruff format --check src tests scripts # formatting
pytest                        # 67 tests, ~11 s
python scripts/generate_report.py   # regenerate the README numbers
```

Continuous integration runs ruff and the full test suite on Python 3.10, 3.11
and 3.12. Contributions are welcome - see
[CONTRIBUTING.md](CONTRIBUTING.md).

## Roadmap

- [ ] Walk-forward validation instead of a single train/test split
- [ ] Probability-calibrated position sizing (fractional Kelly)
- [ ] Additional features (volume, returns lags, technical indicators)
- [ ] Live-paper-trading connector (broker API)
- [ ] Hyperparameter optimization reports (Optuna dashboards)

## License

Released under the [MIT License](LICENSE) - free to use, modify and
distribute with attribution.
