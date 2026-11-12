"""Regenerate the benchmark sections of the README and methodology docs.

``results.json`` is the single source of truth for every performance figure,
date and ranking shown in the documentation.  This script reads that file and
replaces the content between explicit HTML markers, so the surrounding prose
is preserved and the operation is idempotent.

Usage::

    python scripts/update_readme.py --symbol AMZN

It is also imported by :mod:`scripts.generate_report` so a full benchmark run
keeps the documentation in sync automatically.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
README_FILE = REPO_ROOT / "README.md"
METHODOLOGY_FILE = REPO_ROOT / "docs" / "methodology.md"

HERO_START = "<!-- BENCHMARK-HERO:START -->"
HERO_END = "<!-- BENCHMARK-HERO:END -->"
TABLE_START = "<!-- BENCHMARK-TABLE:START -->"
TABLE_END = "<!-- BENCHMARK-TABLE:END -->"
INSIGHTS_START = "<!-- BENCHMARK-INSIGHTS:START -->"
INSIGHTS_END = "<!-- BENCHMARK-INSIGHTS:END -->"
LSTM_START = "<!-- BENCHMARK-LSTM:START -->"
LSTM_END = "<!-- BENCHMARK-LSTM:END -->"
METHODOLOGY_START = "<!-- METHODOLOGY-BENCHMARK:START -->"
METHODOLOGY_END = "<!-- METHODOLOGY-BENCHMARK:END -->"

# Strategies are displayed in a stable order rather than JSON insertion order.
STRATEGY_ORDER = ["lstm", "randomforest", "xgboost", "svm", "knn", "ma", "rsi", "buy_and_hold"]

DISPLAY_NAMES = {
    "lstm": "LSTM",
    "randomforest": "Random Forest",
    "xgboost": "XGBoost",
    "svm": "SVM",
    "knn": "KNN",
    "ma": "MA crossover",
    "rsi": "RSI",
    "buy_and_hold": "Buy & Hold",
}


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def _fmt_pct(value: Any, *, compact: bool = False) -> str:
    """Format a percentage value, or return an em dash when it is missing."""
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{number:.2f}{'%' if compact else ' %'}"


def _fmt_num(value: Any) -> str:
    """Format a ratio with two decimals, or return an em dash."""
    if value is None:
        return "—"
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "—"


def _fmt_trades(value: Any) -> str:
    """Format a trade counter without a trailing ``.0``."""
    if value is None:
        return "—"
    try:
        return str(int(round(float(value))))
    except (TypeError, ValueError):
        return "—"


def _fmt_capital(value: Any) -> str:
    """Format an initial-capital amount."""
    if value is None:
        return "—"
    try:
        return f"{float(value):,.2f}"
    except (TypeError, ValueError):
        return "—"


def _fmt_train_ratio(value: Any) -> str:
    """Format the train ratio as a percentage."""
    if value is None:
        return "—"
    try:
        return f"{float(value) * 100:.0f}%"
    except (TypeError, ValueError):
        return "—"


def _fmt_observations(value: Any) -> str:
    """Format an observation count with thousands separators."""
    if value is None:
        return "—"
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "—"


def _display_name(key: str) -> str:
    """Human-readable label for a strategy key."""
    return DISPLAY_NAMES.get(key.lower(), key.replace("_", " ").title())


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------
def load_results(symbol: str) -> dict[str, Any]:
    """Load ``outputs/<SYMBOL>/results.json``.

    Args:
        symbol: Ticker symbol, e.g. ``"AMZN"``.

    Returns:
        Parsed results dictionary.

    Raises:
        FileNotFoundError: If the benchmark file does not exist.
        ValueError: If the JSON structure is invalid.
    """
    path = REPO_ROOT / "outputs" / symbol.upper() / "results.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Benchmark results not found: {path}. "
            "Run `python scripts/generate_report.py --symbol "
            f"{symbol.upper()}` first."
        )

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("strategies"), dict):
        raise ValueError(f"Invalid results.json structure in {path}.")
    return data


def _ordered_strategies(results: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Return ``(key, metrics)`` pairs in display order."""
    strategies = results.get("strategies", {})
    keys = [key for key in STRATEGY_ORDER if key in strategies]
    keys.extend(key for key in strategies if key not in STRATEGY_ORDER)
    return [(key, strategies[key]) for key in keys if isinstance(strategies[key], dict)]


def _return_value(metrics: dict[str, Any]) -> float:
    """Sort key for total return, treating missing values as worst."""
    value = metrics.get("total_return_pct")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("-inf")


def _best_and_worst(results: dict[str, Any]) -> tuple[tuple[str, dict] | None, tuple[str, dict] | None]:
    """Return the best and worst predictive strategies (excluding Buy & Hold)."""
    candidates = [(key, metrics) for key, metrics in _ordered_strategies(results) if key != "buy_and_hold"]
    if not candidates:
        return None, None
    best = max(candidates, key=lambda item: _return_value(item[1]))
    worst = min(candidates, key=lambda item: _return_value(item[1]))
    return best, worst


def _metadata(results: dict[str, Any], symbol: str) -> dict[str, Any]:
    """Return the metadata block, with a symbol fallback."""
    metadata = results.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}
    return {"symbol": symbol, **metadata}


# ---------------------------------------------------------------------------
# Markdown generators
# ---------------------------------------------------------------------------
def generate_hero(results: dict[str, Any], symbol: str) -> str:
    """Markdown for the README hero chart."""
    del results  # Kept for a uniform generator signature.
    return f"![{symbol} strategy comparison](outputs/{symbol}/{symbol}_equity_comparison.png)"


def generate_benchmark_table(results: dict[str, Any], symbol: str) -> str:
    """Generate the out-of-sample results table."""
    meta = _metadata(results, symbol)
    lines = [
        f"**Symbol:** {meta['symbol']}",
        "",
        f"**Out-of-sample period:** {meta.get('test_start', 'N/A')} to {meta.get('test_end', 'N/A')}",
        "",
        f"**Initial capital:** {_fmt_capital(meta.get('initial_capital'))}",
        "",
        f"**Training ratio:** {_fmt_train_ratio(meta.get('train_ratio'))}",
        "",
        "",
        "| Strategy | Total return | Ann. return | Volatility | Sharpe | Max DD | Win rate | Trades |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for key, metrics in _ordered_strategies(results):
        lines.append(
            f"| {_display_name(key)}"
            f" | {_fmt_pct(metrics.get('total_return_pct'))}"
            f" | {_fmt_pct(metrics.get('annualized_return_pct'))}"
            f" | {_fmt_pct(metrics.get('volatility_pct'))}"
            f" | {_fmt_num(metrics.get('sharpe_ratio'))}"
            f" | {_fmt_pct(metrics.get('max_drawdown_pct'))}"
            f" | {_fmt_pct(metrics.get('win_rate_pct'))}"
            f" | {_fmt_trades(metrics.get('n_trades'))} |"
        )

    lines.extend(
        [
            "",
            "",
            f"Full metrics: [`results.json`](outputs/{meta['symbol']}/results.json) | "
            f"[`metrics_summary.csv`](outputs/{meta['symbol']}/metrics_summary.csv)",
        ]
    )
    return "\n".join(lines)


def generate_insights(results: dict[str, Any], symbol: str) -> str:
    """Generate the short interpretation block below the results table."""
    meta = _metadata(results, symbol)
    strategies = dict(_ordered_strategies(results))
    best, worst = _best_and_worst(results)
    lstm = strategies.get("lstm")
    buy_and_hold = strategies.get("buy_and_hold")

    lines = [
        "### What We Learn from These Numbers",
        "",
        f"- **Benchmark symbol:** {meta['symbol']}. Results are specific to this asset and evaluation period.",
    ]

    if best is not None:
        best_name, best_metrics = best
        lines.append(
            f"- **Best-performing strategy:** {_display_name(best_name)} "
            f"({_fmt_pct(best_metrics.get('total_return_pct'), compact=True)}). "
            "This ranking applies only to the current evaluation window."
        )
    if worst is not None:
        worst_name, worst_metrics = worst
        lines.append(
            f"- **Worst-performing strategy:** {_display_name(worst_name)} "
            f"({_fmt_pct(worst_metrics.get('total_return_pct'), compact=True)})."
        )

    if lstm is not None:
        lines.extend(
            [
                f"- **LSTM performance:** {_fmt_pct(lstm.get('total_return_pct'), compact=True)} total return.",
                f"- **LSTM risk-adjusted performance:** Sharpe ratio of {_fmt_num(lstm.get('sharpe_ratio'))}. "
                "This figure should be interpreted cautiously and independently revalidated.",
                f"- **LSTM win rate:** {_fmt_pct(lstm.get('win_rate_pct'), compact=True)}. "
                "A high win rate alone does not establish a profitable or robust strategy.",
            ]
        )

    if buy_and_hold is not None:
        lines.append(
            f"- **Buy & Hold benchmark:** {_fmt_pct(buy_and_hold.get('total_return_pct'), compact=True)} total return."
        )

    lines.extend(
        [
            "",
            "- **Backtesting limitations:** Historical performance does not establish a persistent trading edge. "
            "Walk-forward validation and independent out-of-sample testing are necessary.",
            "",
            "- **Execution assumptions:** Transaction costs are modeled according to the configured assumptions. "
            "Slippage, borrowing fees and market impact should also be considered.",
            "",
            f"Full metric dictionaries: [`results.json`](outputs/{meta['symbol']}/results.json) | "
            f"[`metrics_summary.csv`](outputs/{meta['symbol']}/metrics_summary.csv).",
        ]
    )
    return "\n".join(lines)


def generate_lstm_images(results: dict[str, Any], symbol: str) -> str:
    """Generate the LSTM diagnostic image block when the files exist."""
    del results  # Kept for a uniform generator signature.
    images = [
        ("LSTM equity curve and drawdown", f"outputs/{symbol}/{symbol}_lstm_equity_curve.png"),
        ("LSTM monthly returns heatmap", f"outputs/{symbol}/{symbol}_lstm_monthly_heatmap.png"),
        ("LSTM PnL distribution", f"outputs/{symbol}/{symbol}_lstm_pnl_distribution.png"),
    ]
    return "\n\n".join(f"![{alt}]({path})" for alt, path in images if (REPO_ROOT / path).is_file())


def generate_methodology_snapshot(results: dict[str, Any], symbol: str) -> str:
    """Generate the benchmark snapshot embedded in docs/methodology.md."""
    meta = _metadata(results, symbol)
    lines = [
        f"**Symbol:** `{meta['symbol']}`",
        "",
        f"**Training window:** {meta.get('train_start', 'N/A')} → {meta.get('train_end', 'N/A')}",
        "",
        f"**Evaluation window:** {meta.get('test_start', 'N/A')} → {meta.get('test_end', 'N/A')}",
        "",
        f"**Observations:** {_fmt_observations(meta.get('n_observations'))} total "
        f"({_fmt_observations(meta.get('n_train_observations'))} training / "
        f"{_fmt_observations(meta.get('n_test_observations'))} test)",
        "",
        f"**Backtest settings:** initial capital {_fmt_capital(meta.get('initial_capital'))}; "
        "50 units per position; transaction cost of 0.0035 per unit with a 0.35 minimum; "
        "stop-loss taken from each strategy's hyperparameters.",
        "",
        "| Strategy | Total return | Annualized return | Sharpe | Max DD | Win rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for key, metrics in _ordered_strategies(results):
        lines.append(
            f"| {_display_name(key)}"
            f" | {_fmt_pct(metrics.get('total_return_pct'))}"
            f" | {_fmt_pct(metrics.get('annualized_return_pct'))}"
            f" | {_fmt_num(metrics.get('sharpe_ratio'))}"
            f" | {_fmt_pct(metrics.get('max_drawdown_pct'))}"
            f" | {_fmt_pct(metrics.get('win_rate_pct'))} |"
        )

    lines.extend(
        [
            "",
            f"Generated from [`outputs/{meta['symbol']}/results.json`]"
            f"(../outputs/{meta['symbol']}/results.json) by `scripts/update_readme.py`.",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# File updates
# ---------------------------------------------------------------------------
def replace_section(content: str, start: str, end: str, replacement: str) -> str:
    """Replace the content between two markers.

    Raises:
        ValueError: If either marker is missing or duplicated.
    """
    if content.count(start) != 1 or content.count(end) != 1:
        raise ValueError(f"Expected exactly one occurrence of {start!r} and {end!r}.")

    start_index = content.index(start) + len(start)
    end_index = content.index(end)
    if start_index > end_index:
        raise ValueError(f"Incorrect marker order: {start!r}, {end!r}")

    return content[:start_index] + "\n\n" + replacement.strip() + "\n\n" + content[end_index:]


def update_readme(symbol: str, results: dict[str, Any]) -> Path:
    """Regenerate the benchmark sections of README.md."""
    content = README_FILE.read_text(encoding="utf-8")
    content = replace_section(content, HERO_START, HERO_END, generate_hero(results, symbol))
    content = replace_section(content, TABLE_START, TABLE_END, generate_benchmark_table(results, symbol))
    content = replace_section(content, INSIGHTS_START, INSIGHTS_END, generate_insights(results, symbol))
    content = replace_section(content, LSTM_START, LSTM_END, generate_lstm_images(results, symbol))
    README_FILE.write_text(content, encoding="utf-8")
    return README_FILE


def update_methodology(symbol: str, results: dict[str, Any]) -> Path:
    """Regenerate the benchmark snapshot in docs/methodology.md."""
    if not METHODOLOGY_FILE.is_file():
        raise FileNotFoundError(f"Methodology file not found: {METHODOLOGY_FILE}")

    content = METHODOLOGY_FILE.read_text(encoding="utf-8")
    content = replace_section(
        content,
        METHODOLOGY_START,
        METHODOLOGY_END,
        generate_methodology_snapshot(results, symbol),
    )
    METHODOLOGY_FILE.write_text(content, encoding="utf-8")
    return METHODOLOGY_FILE


def update_docs(symbol: str) -> tuple[Path, Path]:
    """Update README.md and docs/methodology.md from results.json.

    Args:
        symbol: Ticker symbol, e.g. ``"AMZN"``.

    Returns:
        The paths of the updated README and methodology files.
    """
    symbol = symbol.strip().upper()
    results = load_results(symbol)
    readme_path = update_readme(symbol, results)
    methodology_path = update_methodology(symbol, results)
    print(f"Documentation updated from {REPO_ROOT / 'outputs' / symbol / 'results.json'}")
    return readme_path, methodology_path


def main() -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Update README.md and docs/methodology.md from outputs/<SYMBOL>/results.json."
    )
    parser.add_argument(
        "--symbol",
        default="AMZN",
        help="Ticker symbol, e.g. AMZN, AAPL, MSFT (default: AMZN).",
    )
    args = parser.parse_args()

    update_docs(args.symbol)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
