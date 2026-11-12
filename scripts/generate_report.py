"""
Regenerate the README benchmark table and charts.

Runs every strategy shipped with pre-trained artifacts on the selected
symbol's test window and computes the Buy & Hold benchmark.

Outputs:
- outputs/<SYMBOL>/metrics_summary.csv
- outputs/<SYMBOL>/results.json
- outputs/<SYMBOL>/<SYMBOL>_equity_comparison.png
- outputs/<SYMBOL>/<SYMBOL>_lstm_equity_curve.png
- outputs/<SYMBOL>/<SYMBOL>_lstm_monthly_heatmap.png
- outputs/<SYMBOL>/<SYMBOL>_lstm_pnl_distribution.png
- README.md and docs/methodology.md benchmark sections (via update_readme.py)

Usage:
    python scripts/generate_report.py --symbol AMZN
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from dl_trading.backtesting.backtester import Backtester, BacktesterParameters
from dl_trading.data.loader import load_local_csv
from dl_trading.pipeline import build_strategy, ensure_rsi_defaults, load_or_default_hyperparams

REPO_ROOT = Path(__file__).resolve().parents[1]
SYMBOL = "AMZN"
TRAIN_RATIO = 0.8
INITIAL_CAPITAL = 15_000.0
TRADE_UNITS = 50

# Strategies shipped with pre-trained artifacts, in display order.
STRATEGIES = ["lstm", "randomforest", "xgboost", "svm", "knn", "ma", "rsi"]

DISPLAY_NAMES = {
    "lstm": "LSTM (deep learning)",
    "randomforest": "Random Forest",
    "xgboost": "XGBoost",
    "svm": "SVM",
    "knn": "KNN",
    "ma": "MA crossover",
    "rsi": "RSI",
}


def run_strategy(
    name: str,
    symbol: str,
    test_data: pd.DataFrame,
    output_dir: Path,
) -> tuple[dict, pd.Series]:
    """Backtest one strategy and generate its diagnostic plots."""

    try:
        hyperparams = load_or_default_hyperparams(
            symbol,
            name,
            REPO_ROOT / "artifacts",
        )
    except FileNotFoundError:
        hyperparams = {}

    if name == "rsi":
        hyperparams = ensure_rsi_defaults(hyperparams)
        hyperparams.setdefault("stop_loss", 0.03)

    strategy = build_strategy(
        name,
        symbol,
        hyperparams,
        REPO_ROOT / "artifacts",
    )

    params = BacktesterParameters(
        stop_loss=float(hyperparams["stop_loss"]),
        past_history=int(hyperparams["past_history"]),
        initial_capital=INITIAL_CAPITAL,
        trade_units=TRADE_UNITS,
    )

    backtester = Backtester(
        params,
        strategy_name=name,
        symbol=symbol,
        enable_max_drawdown=False,
    )

    backtester.run_backtest(test_data, strategy)

    results = backtester.results()
    analyzer = backtester.performance()

    metrics = results.metrics
    equity = results.equity_curve["equity"]

    prefix = f"{symbol}_{name}"

    # Individual strategy equity curve
    analyzer.plot_equity_curve(
        title=f"{symbol} - {DISPLAY_NAMES[name]} equity curve",
        save_path=output_dir / f"{prefix}_equity_curve.png",
    )

    # LSTM diagnostic plots
    if name == "lstm":
        analyzer.plot_monthly_returns_heatmap(
            save_path=output_dir / f"{symbol}_lstm_monthly_heatmap.png",
        )

        analyzer.plot_trades_distribution(
            save_path=output_dir / f"{symbol}_lstm_pnl_distribution.png",
        )

        analyzer.plot_equity_curve(
            title=f"{symbol} - LSTM equity curve and drawdown",
            save_path=output_dir / f"{symbol}_lstm_equity_curve.png",
        )

    return metrics, equity


def parse_args():
    parser = argparse.ArgumentParser(description="Generate a trading performance report.")
    parser.add_argument(
        "--symbol",
        type=str,
        default="AMZN",
        help="Ticker symbol, e.g. AMZN, AAPL, MSFT, NVDA",
    )
    return parser.parse_args()


def buy_and_hold_equity(test_data: pd.DataFrame) -> pd.Series:
    """Equity curve of buying TRADE_UNITS at the first test close and holding."""
    price = test_data["Adj.Close"]
    initial_investment = price.iloc[0] * TRADE_UNITS
    return price * TRADE_UNITS - initial_investment + INITIAL_CAPITAL


def main() -> int:
    args = parse_args()
    symbol = args.symbol.strip().upper()

    # ----- Directories -----
    output_dir = REPO_ROOT / "outputs" / symbol
    assets_dir = output_dir

    output_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    # ----- Load market data -----
    data_path = REPO_ROOT / "data" / f"{symbol}.csv"

    if not data_path.exists():
        raise FileNotFoundError(
            f"Data file not found: {data_path}\nPlease add data/{symbol}.csv before running the report."
        )

    print(f"Loading market data for {symbol}...", flush=True)

    full_data = load_local_csv(data_path)

    if full_data.empty:
        raise ValueError(f"No market data available for {symbol}.")

    split_index = int(len(full_data) * TRAIN_RATIO)

    if split_index <= 0 or split_index >= len(full_data):
        raise ValueError(f"Insufficient data for {symbol}: {len(full_data)} observations.")

    test_data = full_data.iloc[split_index:]

    print(
        f"Symbol: {symbol} | Training observations: {split_index} | Test observations: {len(test_data)}",
        flush=True,
    )

    # ----- Run strategies -----
    all_metrics: dict[str, dict] = {}
    equity_curves: dict[str, pd.Series] = {}

    for name in STRATEGIES:
        print(f"Backtesting {name} on {symbol}...", flush=True)

        metrics, equity = run_strategy(
            name=name,
            symbol=symbol,
            test_data=test_data,
            output_dir=output_dir,
        )

        all_metrics[name] = metrics
        equity_curves[name] = equity

    # ----- Buy & Hold benchmark -----
    bh_equity = buy_and_hold_equity(test_data)

    bh_return = (bh_equity.iloc[-1] / INITIAL_CAPITAL - 1) * 100

    bh_daily = bh_equity.pct_change().dropna()

    bh_volatility = bh_daily.std() * (252**0.5) * 100 if not bh_daily.empty else 0.0

    bh_sharpe = bh_daily.mean() / bh_daily.std() * (252**0.5) if len(bh_daily) > 1 and bh_daily.std() > 0 else 0.0

    bh_annualized = ((bh_equity.iloc[-1] / INITIAL_CAPITAL) ** (252 / len(bh_equity)) - 1) * 100

    all_metrics["buy_and_hold"] = {
        "total_return_pct": round(bh_return, 4),
        "annualized_return_pct": round(bh_annualized, 4),
        "volatility_pct": round(bh_volatility, 4),
        "sharpe_ratio": round(bh_sharpe, 4),
        "n_trades": 1,
    }

    # ----- Summary CSV -----
    rows = []

    for name, metrics in all_metrics.items():
        rows.append(
            {
                "strategy": DISPLAY_NAMES.get(name, "Buy & Hold"),
                "total_return_%": metrics.get("total_return_pct"),
                "annualized_return_%": metrics.get("annualized_return_pct"),
                "volatility_%": metrics.get("volatility_pct"),
                "sharpe": metrics.get("sharpe_ratio"),
                "sortino": metrics.get("sortino_ratio"),
                "max_drawdown_%": metrics.get("max_drawdown_pct"),
                "win_rate_%": metrics.get("win_rate_pct"),
                "profit_factor": metrics.get("profit_factor"),
                "trades": int(metrics.get("n_trades", 0)),
            }
        )

    summary = pd.DataFrame(rows)

    summary.to_csv(
        output_dir / "metrics_summary.csv",
        index=False,
    )

    # ----- Results JSON -----
    metadata = {
        "symbol": symbol,
        "dataset_start": full_data.index[0].strftime("%Y-%m-%d"),
        "dataset_end": full_data.index[-1].strftime("%Y-%m-%d"),
        "train_start": full_data.index[0].strftime("%Y-%m-%d"),
        "train_end": full_data.index[split_index - 1].strftime("%Y-%m-%d"),
        "test_start": test_data.index[0].strftime("%Y-%m-%d"),
        "test_end": test_data.index[-1].strftime("%Y-%m-%d"),
        "initial_capital": INITIAL_CAPITAL,
        "train_ratio": TRAIN_RATIO,
        "n_observations": len(full_data),
        "n_train_observations": split_index,
        "n_test_observations": len(test_data),
    }

    payload = {
        "metadata": metadata,
        "strategies": all_metrics,
    }

    (output_dir / "results.json").write_text(
        json.dumps(payload, indent=2, default=str),
        encoding="utf-8",
    )

    # ----- Hero chart -----
    plt.figure(figsize=(12, 6))

    colors = {
        "lstm": "#d62728",
        "ma": "#1f77b4",
        "rsi": "#2ca02c",
    }

    for name in ("lstm", "ma", "rsi"):
        if name in equity_curves:
            plt.plot(
                equity_curves[name].index,
                equity_curves[name],
                label=DISPLAY_NAMES[name],
                color=colors.get(name),
            )

    plt.plot(
        bh_equity.index,
        bh_equity,
        label="Buy & Hold",
        color="grey",
        linestyle="--",
        alpha=0.8,
    )

    plt.axhline(
        INITIAL_CAPITAL,
        color="black",
        linewidth=0.7,
        alpha=0.4,
    )

    plt.title(f"{symbol} - Out-of-sample equity curves ({test_data.index[0]:%Y-%m} to {test_data.index[-1]:%Y-%m})")

    plt.xlabel("Date")
    plt.ylabel("Portfolio value ($)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    hero_path = output_dir / f"{symbol}_equity_comparison.png"
    plt.savefig(hero_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Hero chart saved: {hero_path}")

    # ----- Console output -----
    print("\n" + "=" * 70)
    print(f"PERFORMANCE REPORT: {symbol}")
    print("=" * 70)

    print(summary.to_string(index=False))

    print("\nReport generated successfully.")
    print(f"Symbol: {symbol}")
    print(f"Metrics: {output_dir / 'metrics_summary.csv'}")
    print(f"Results: {output_dir / 'results.json'}")
    print(f"Figures: {assets_dir}")

    # ----- Documentation -----
    # Keep the README and methodology benchmark sections in sync with the
    # freshly generated results.json.  The import is local because this module
    # lives next to scripts/update_readme.py.
    from update_readme import update_docs

    update_docs(symbol)

    return 0


if __name__ == "__main__":
    sys.exit(main())
