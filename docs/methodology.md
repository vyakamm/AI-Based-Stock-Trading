# Methodology

This document describes how the framework turns daily OHLCV data into features,
trains its models, generates trading signals, executes simulated trades and
computes the performance metrics reported in the README.

The benchmark snapshot at the end of this page is generated from
`outputs/<SYMBOL>/results.json` by `scripts/update_readme.py`. Do not edit that
section by hand.

## 1. Data

The canonical input schema is:

| Column | Meaning | Used by |
|---|---|---|
| `Date` | Trading day (DataFrame index) | All components |
| `Open` | Opening price | Feature engineering |
| `High` | Daily high | Feature engineering |
| `Low` | Daily low | Feature engineering |
| `Close` | Unadjusted closing price | Optional / reference |
| `Volume` | Daily volume | Optional / reference |
| `Adj.Close` | Split- and dividend-adjusted close | Target, execution, equity |

Data is loaded from a local CSV (`data/<SYMBOL>.csv`) or downloaded from Yahoo
Finance. The loader normalises Yahoo's `Adj Close` spelling to `Adj.Close`,
parses the date index and sorts the rows chronologically.

The default split is chronological and uses 80% of the observations for
training and the remaining 20% for evaluation:

```text
train = data[0 : int(len(data) * 0.8)]
test  = data[int(len(data) * 0.8) :]
```

There is no shuffling, so the test window always comes after the training
window.

## 2. Features and target

For a sample anchored at day `i`, the model observes the `past_history` days
`i - past_history` through `i - 1`. For every day in that window, two features
are computed:

```text
open_gap    = Open - Adj.Close   # overnight gap proxy
daily_range = High - Low         # intraday range
```

The target is the next-day change of the adjusted close:

```text
y[i] = Adj.Close[i] - Adj.Close[i - 1]
```

This is strictly causal: the feature window ends at `i - 1`, before the target
day `i`.

Classical ML models receive a flattened vector of length
`2 * past_history`. The LSTM receives a two-row array of shape
`(2, past_history)`; the first row is the `open_gap` channel and the second row
is the `daily_range` channel.

## 3. Models

### 3.1 LSTM

The deep-learning model is a stacked Keras LSTM:

- input shape `(2, past_history)`,
- `stack_depth` LSTM layers with `number_units_per_layer` units,
- dropout and recurrent dropout of 0.5,
- a `Dense(1)` output,
- Adam optimiser and mean-squared-error loss.

Training uses early stopping on `val_loss` with a patience of 10 epochs and
restores the best weights. The validation set is the test split described in
section 1; this is a known limitation (see section 9).

### 3.2 Classical machine learning

| Model | Estimator | Main hyperparameters |
|---|---|---|
| Random Forest | `RandomForestRegressor` | `n_estimators`, `max_depth`, `random_state=42` |
| XGBoost | `XGBRegressor` | `n_estimators`, `max_depth`, `learning_rate`, `random_state=42` |
| SVM | `SVR` | `kernel`, `C`, `gamma="scale"` |
| KNN | `KNeighborsRegressor` | `n_neighbors`, `weights` |

All of them are regression models trained on the next-day price change. They
share the same `fit` / `predict` / `predict_price` interface.

### 3.3 Technical strategies

- **Moving-average crossover:** BUY when the short simple moving average is
  above the long one, SELL when it is below, HOLD otherwise (or during the
  warm-up period).
- **RSI:** Wilder-smoothed relative strength index. BUY when RSI is at or below
  the oversold threshold, SELL when it is at or above the overbought threshold,
  HOLD otherwise.

## 4. Signal generation

For ML and DL strategies, the model prediction is mapped to a signal as
follows:

```text
prediction > 0  -> BUY
prediction <= 0 -> SELL
```

Technical strategies use their own rules described above. A strategy is
expected to return one of `HOLD`, `BUY`, `SELL` or `CLOSE` (the last one is
produced by the risk manager).

## 5. Backtest engine

The backtester replays the test window one trading day at a time. At day `i`:

1. the strategy receives the window of the `past_history` previous days,
2. an open position is checked against the stop loss first; if the adverse move
   from the entry price exceeds `stop_loss`, a `CLOSE` signal is synthesized,
3. the resulting signal is executed at the `Adj.Close` price of day `i`,
4. the portfolio is marked to market and appended to the equity curve.

### 5.1 Position accounting

A fixed number of `trade_units` (default: 50) is traded per position. Long and
short positions are supported.

```text
Open long:   cash -= price * units + cost
Open short:  cash += price * units - cost
Close long:  cash += price * units - cost
Close short: cash -= price * units + cost
Equity:      cash + price * units   (long)
             cash - price * units   (short)
             cash                   (flat)
```

The initial capital is 15,000 by default.

### 5.2 Transaction costs

Every transaction pays:

```text
cost = max(units * transaction_cost, min_transaction_cost)
```

The defaults are `transaction_cost=0.0035` and `min_transaction_cost=0.35`.

### 5.3 Stop loss

The stop loss is a relative adverse move from the entry price:

```text
long:  (price - entry_price) / entry_price <= -stop_loss
short: (price - entry_price) / entry_price >=  stop_loss
```

The stop is evaluated on the daily close, not on the intraday high or low.

## 6. Performance metrics

| Metric | Definition |
|---|---|
| Total return | `(final equity - initial capital) / initial capital * 100` |
| Annualized return | CAGR implied by the total return over the calendar duration |
| Volatility | Standard deviation of daily equity returns, annualized by `sqrt(252)` |
| Sharpe ratio | Mean daily excess return divided by its standard deviation, annualized by `sqrt(252)` |
| Sortino ratio | Mean excess return divided by downside deviation, annualized by `sqrt(252)` |
| Max drawdown | Deepest peak-to-trough drop of the equity curve, in currency and percent |
| Calmar ratio | Annualized return divided by the absolute max drawdown percentage |
| Recovery factor | Net profit divided by the absolute max drawdown |
| Win rate | Share of closed trades with positive PnL |
| Profit factor | Gross gains divided by gross losses |
| Payoff ratio | Average win divided by the absolute average loss |
| Consecutive wins/losses | Longest run of winning or losing closed trades |
| Average trade duration | Average number of days between an entry and its close |
| Positive months | Share of calendar months with a positive return |
| Risk of ruin | Gambler's-ruin heuristic based on win rate, payoff ratio and risk per trade |
| VaR daily/monthly | Historical value at risk at 95% confidence, in currency |
| `n_trades` | Number of order records (entries and exits), not round trips |

## 7. Benchmark protocol and reproducibility

The benchmark is regenerated with:

```bash
python scripts/generate_report.py --symbol AMZN
```

This command:

- loads the bundled data and the pre-trained artifacts,
- backtests all registered strategies on the chronological test window,
- writes `outputs/<SYMBOL>/results.json` and `metrics_summary.csv`,
- regenerates the equity-curve and LSTM diagnostic charts,
- updates the benchmark sections of `README.md` and this document.

To refresh only the documentation from an existing `results.json`:

```bash
python scripts/update_readme.py --symbol AMZN
```

The test suite and linter can be run with:

```bash
ruff check src tests scripts
ruff format --check src tests scripts
pytest
```

Continuous integration runs the same checks on Python 3.10, 3.11 and 3.12
(see `.github/workflows/ci.yml`).

## 8. Current benchmark snapshot

<!-- METHODOLOGY-BENCHMARK:START -->

**Symbol:** `AMZN`

**Training window:** 2022-01-03 → 2025-12-15

**Evaluation window:** 2025-12-16 → 2026-12-11

**Observations:** 1,241 total (992 training / 249 test)

**Backtest settings:** initial capital 15,000.00; 50 units per position; transaction cost of 0.0035 per unit with a 0.35 minimum; stop-loss taken from each strategy's hyperparameters.

| Strategy | Total return | Annualized return | Sharpe | Max DD | Win rate |
|---|---:|---:|---:|---:|---:|
| LSTM | 45.72 % | 61.15 % | 2.97 | -9.23 % | 67.21 % |
| Random Forest | 41.32 % | 46.60 % | 1.96 | -8.35 % | 56.72 % |
| XGBoost | 8.58 % | 9.53 % | 0.47 | -23.37 % | 49.38 % |
| SVM | -13.15 % | -14.44 % | -0.44 | -22.44 % | 51.43 % |
| KNN | 26.61 % | 29.82 % | 1.18 | -15.83 % | 50.65 % |
| MA crossover | -17.50 % | -19.48 % | -0.71 | -27.48 % | 35.29 % |
| RSI | 28.21 % | 30.89 % | 1.35 | -10.44 % | 56.76 % |
| Buy & Hold | 9.94 % | 10.07 % | 0.49 | — | — |

Generated from [`outputs/AMZN/results.json`](../outputs/AMZN/results.json) by `scripts/update_readme.py`.

<!-- METHODOLOGY-BENCHMARK:END -->

## 9. Limitations and assumptions

This is a research and teaching framework, not a production trading system.

- **Single chronological split.** The benchmark uses one 80/20 train/test
  split. A walk-forward or purged cross-validation protocol would be more
  robust.
- **Test-set reuse.** The test window is also used as the validation set for
  LSTM early stopping and as the objective window for Optuna. Reported results
  are therefore selection-biased and should be treated as illustrative, not as
  independent out-of-sample evidence.
- **Simplified execution.** Trades execute at the daily close. The model does
  not model intraday fills, slippage, market impact or borrow fees.
- **Close-based stop loss.** The stop is checked on the close, not on the
  intraday path, so it can be more optimistic than a real stop order.
- **Fixed position sizing.** Every position trades 50 units regardless of
  volatility, capital or conviction. Fractional Kelly or volatility targeting
  would be more realistic.
- **Short selling.** Short positions are assumed to be always available and are
  not subject to margin or borrow constraints.
- **LSTM input convention.** The current implementation passes a
  `(2, past_history)` array to Keras. A future revision should use
  `(past_history, 2)` so that days are the time dimension and the two features
  are channels.
- **Trade counter.** `n_trades` counts order records (entry and exit), not
  round trips.
- **Risk-of-ruin heuristic.** The metric is a rough gambler's-ruin
  approximation and depends strongly on the assumed risk per trade.
- **Historical performance.** Past results do not guarantee future returns.
  Nothing in this repository is financial advice.

## Disclaimer

This project is for educational and research purposes only. Backtest results
are computed on historical data with simplifying assumptions and do not
constitute investment advice. Trade at your own risk.
