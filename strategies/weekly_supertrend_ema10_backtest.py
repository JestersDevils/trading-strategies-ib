"""Backtest the weekly Supertrend(10, 3) and EMA(10) long-only strategy.

Signals are calculated from completed weekly bars and, by the selected close-auction
convention, execute at the same bar's recorded Close. Each symbol receives separate
initial capital; the aggregate portfolio is the equal-weight sum of symbol accounts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import vectorbt as vbt


REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]
WEEKS_PER_YEAR = 52


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Folder containing *_Weekly.csv files")
    parser.add_argument("--output-dir", type=Path, default=Path("weekly_supertrend_ema10_outputs"))
    parser.add_argument("--initial-cash", type=float, default=100_000.0, help="Rupees allocated independently per symbol")
    parser.add_argument("--fixed-fee", type=float, default=125.0, help="Rupees charged for every filled order")
    parser.add_argument("--risk-free-rate", type=float, default=0.0, help="Annual decimal rate used for Sharpe and Sortino")
    return parser.parse_args()


def load_ohlc(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if list(frame.columns) != REQUIRED_COLUMNS:
        raise ValueError(f"Expected columns {REQUIRED_COLUMNS}, got {list(frame.columns)}")
    frame["Date"] = pd.to_datetime(frame["Date"], errors="raise")
    if frame["Date"].duplicated().any() or not frame["Date"].is_monotonic_increasing:
        raise ValueError("Dates must be unique and strictly increasing")
    for column in REQUIRED_COLUMNS[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    invalid_ohlc = (
        (frame[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
        | (frame["High"] < frame[["Open", "Low", "Close"]].max(axis=1))
        | (frame["Low"] > frame[["Open", "High", "Close"]].min(axis=1))
    )
    if invalid_ohlc.any():
        raise ValueError(f"Invalid OHLC values in {int(invalid_ohlc.sum())} rows")
    return frame.set_index("Date")


def supertrend(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 10, multiplier: float = 3.0) -> tuple[pd.Series, pd.Series]:
    previous_close = close.shift(1)
    true_range = pd.concat([high - low, (high - previous_close).abs(), (low - previous_close).abs()], axis=1).max(axis=1)
    atr = true_range.ewm(alpha=1 / length, adjust=False, min_periods=length).mean()
    midpoint = (high + low) / 2
    upper_basic = midpoint + multiplier * atr
    lower_basic = midpoint - multiplier * atr
    upper_final = upper_basic.copy()
    lower_final = lower_basic.copy()
    direction = pd.Series(np.nan, index=close.index, dtype=float)

    for index in range(length, len(close)):
        prior = index - 1
        upper_final.iloc[index] = (
            upper_basic.iloc[index]
            if upper_basic.iloc[index] < upper_final.iloc[prior] or close.iloc[prior] > upper_final.iloc[prior]
            else upper_final.iloc[prior]
        )
        lower_final.iloc[index] = (
            lower_basic.iloc[index]
            if lower_basic.iloc[index] > lower_final.iloc[prior] or close.iloc[prior] < lower_final.iloc[prior]
            else lower_final.iloc[prior]
        )
        if close.iloc[index] > upper_final.iloc[prior]:
            direction.iloc[index] = 1.0
        elif close.iloc[index] < lower_final.iloc[prior]:
            direction.iloc[index] = -1.0
        else:
            direction.iloc[index] = direction.iloc[prior]

    line = pd.Series(np.where(direction.eq(1), lower_final, upper_final), index=close.index, dtype=float)
    return line, direction


def generate_signals(close: pd.Series, high: pd.Series, direction: pd.Series, ema: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    entries = pd.Series(False, index=close.index)
    exits = pd.Series(False, index=close.index)
    entry_reason = pd.Series("", index=close.index, dtype=object)
    in_position = False
    reentry_allowed = False

    for index in range(1, len(close)):
        previous = index - 1
        if pd.isna(direction.iloc[index]) or pd.isna(ema.iloc[index]):
            continue
        if in_position:
            if close.iloc[index] < ema.iloc[index]:
                exits.iloc[index] = True
                in_position = False
                reentry_allowed = direction.iloc[index] == 1
            continue

        supertrend_flip_positive = direction.iloc[previous] == -1 and direction.iloc[index] == 1
        broke_prior_high = close.iloc[index] > high.iloc[previous]
        if supertrend_flip_positive:
            entries.iloc[index] = True
            entry_reason.iloc[index] = "supertrend_positive_cross"
            in_position = True
            reentry_allowed = False
        elif reentry_allowed and direction.iloc[index] == 1 and broke_prior_high:
            entries.iloc[index] = True
            entry_reason.iloc[index] = "reentry_above_prior_high"
            in_position = True
            reentry_allowed = False
        elif direction.iloc[index] != 1:
            reentry_allowed = False
    return entries, exits, entry_reason


def longest_streak(values: pd.Series, condition: bool) -> int:
    longest = current = 0
    for value in values:
        if (value > 0) == condition:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def xirr(cashflows: list[tuple[pd.Timestamp, float]]) -> float | None:
    first_date = cashflows[0][0]

    def value(rate: float) -> float:
        return sum(amount / (1 + rate) ** ((date - first_date).days / 365.25) for date, amount in cashflows)

    low, high = -0.9999, 10.0
    low_value, high_value = value(low), value(high)
    while low_value * high_value > 0 and high < 1_000_000:
        high *= 2
        high_value = value(high)
    if low_value * high_value > 0:
        return None
    for _ in range(200):
        middle = (low + high) / 2
        middle_value = value(middle)
        if abs(middle_value) < 1e-10:
            return middle
        if low_value * middle_value <= 0:
            high, high_value = middle, middle_value
        else:
            low, low_value = middle, middle_value
    return (low + high) / 2


def calculate_metrics(equity: pd.Series, trades: pd.DataFrame, risk_free_rate: float) -> dict[str, Any]:
    equity = equity.dropna()
    returns = equity.pct_change().dropna()
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    total_return = equity.iloc[-1] / equity.iloc[0] - 1
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1 if years > 0 and equity.iloc[0] > 0 else None
    running_peak = equity.cummax()
    drawdown = equity / running_peak - 1
    max_drawdown = float(drawdown.min())
    weekly_risk_free = (1 + risk_free_rate) ** (1 / WEEKS_PER_YEAR) - 1
    excess_returns = returns - weekly_risk_free
    volatility = float(returns.std(ddof=1) * math.sqrt(WEEKS_PER_YEAR)) if len(returns) > 1 else None
    sharpe = float(excess_returns.mean() / excess_returns.std(ddof=1) * math.sqrt(WEEKS_PER_YEAR)) if len(returns) > 1 and excess_returns.std(ddof=1) > 0 else None
    downside = excess_returns[excess_returns < 0]
    sortino = float(excess_returns.mean() / downside.std(ddof=1) * math.sqrt(WEEKS_PER_YEAR)) if len(downside) > 1 and downside.std(ddof=1) > 0 else None
    calmar = float(cagr / abs(max_drawdown)) if cagr is not None and max_drawdown < 0 else None
    var_95 = float(returns.quantile(0.05)) if not returns.empty else None
    expected_shortfall_95 = float(returns[returns <= var_95].mean()) if var_95 is not None else None
    closed = trades.loc[trades["Status"] == "Closed"].copy() if not trades.empty else trades
    pnl = closed["PnL"] if not closed.empty else pd.Series(dtype=float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gross_loss = abs(losses.sum())
    profit_factor = float(wins.sum() / gross_loss) if gross_loss > 0 else None
    payoff_ratio = float(wins.mean() / abs(losses.mean())) if not wins.empty and not losses.empty else None
    return {
        "start": equity.index[0].isoformat(), "end": equity.index[-1].isoformat(), "start_value": float(equity.iloc[0]),
        "end_value": float(equity.iloc[-1]), "total_return": float(total_return), "cagr": cagr,
        "xirr": xirr([(equity.index[0], -float(equity.iloc[0])), (equity.index[-1], float(equity.iloc[-1]))]),
        "annualized_volatility": volatility, "sharpe": sharpe, "sortino": sortino, "calmar": calmar,
        "max_drawdown": max_drawdown, "var_95_historical_weekly": var_95, "expected_shortfall_95_historical_weekly": expected_shortfall_95,
        "closed_trade_count": int(len(closed)), "winning_trade_count": int(len(wins)), "losing_trade_count": int(len(losses)),
        "win_rate": float(len(wins) / len(closed)) if len(closed) else None, "profit_factor": profit_factor,
        "payoff_ratio": payoff_ratio, "expectancy_rupees": float(pnl.mean()) if not pnl.empty else None,
        "average_trade_return": float(closed["Return"].mean()) if not closed.empty else None,
        "average_holding_weeks": float(closed["HoldingWeeks"].mean()) if not closed.empty else None,
        "max_consecutive_wins": longest_streak(pnl, True), "max_consecutive_losses": longest_streak(pnl, False),
    }


def main() -> None:
    args = parse_arguments()
    files = sorted(args.data_dir.glob("*_Weekly.csv"))
    if not files:
        raise FileNotFoundError(f"No *_Weekly.csv files found in {args.data_dir}")
    config = {"strategy": "weekly_supertrend_10_3_ema_10_prior_high_reentry", "initial_cash_per_symbol": args.initial_cash, "fixed_fee_per_order": args.fixed_fee, "risk_free_rate": args.risk_free_rate, "execution": "completed weekly-bar close signal filled at that bar Close"}
    run_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    output_dir = args.output_dir / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    all_equity: list[pd.Series] = []
    all_trades: list[pd.DataFrame] = []
    all_orders: list[pd.DataFrame] = []
    symbol_metrics: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []

    for path in files:
        symbol = path.stem.rsplit("_", 2)[0]
        try:
            ohlc = load_ohlc(path)
            ema = ohlc["Close"].ewm(span=10, adjust=False, min_periods=10).mean()
            supertrend_line, direction = supertrend(ohlc["High"], ohlc["Low"], ohlc["Close"])
            entries, exits, entry_reason = generate_signals(ohlc["Close"], ohlc["High"], direction, ema)
            portfolio = vbt.Portfolio.from_signals(ohlc["Close"], entries, exits, init_cash=args.initial_cash, size=np.inf, size_type="amount", fees=0.0, fixed_fees=args.fixed_fee, freq="W")
            equity = portfolio.value().rename(symbol)
            trades = portfolio.trades.records_readable.copy()
            orders = portfolio.orders.records_readable.copy()
            if not trades.empty:
                trades["Symbol"] = symbol
                trades["HoldingWeeks"] = (pd.to_datetime(trades["Exit Timestamp"]) - pd.to_datetime(trades["Entry Timestamp"])).dt.days / 7
            if not orders.empty:
                orders["Symbol"] = symbol
            metrics = calculate_metrics(equity, trades, args.risk_free_rate)
            metrics["symbol"] = symbol
            metrics["source_file"] = str(path)
            metrics["entry_signals"] = int(entries.sum())
            metrics["exit_signals"] = int(exits.sum())
            metrics["open_trade_count"] = int((trades["Status"] == "Open").sum()) if not trades.empty else 0
            all_equity.append(equity)
            all_trades.append(trades)
            all_orders.append(orders)
            symbol_metrics.append(metrics)
            pd.DataFrame({"Open": ohlc["Open"], "High": ohlc["High"], "Low": ohlc["Low"], "Close": ohlc["Close"], "EMA10": ema, "Supertrend": supertrend_line, "SupertrendDirection": direction, "Entry": entries, "Exit": exits, "EntryReason": entry_reason}).to_csv(output_dir / f"{symbol}_signals.csv")
        except (ValueError, pd.errors.ParserError) as error:
            rejected.append({"source_file": str(path), "reason": str(error)})

    if not all_equity:
        raise RuntimeError("Every source file failed validation; see rejected_files.csv")
    portfolio_index = pd.DatetimeIndex(sorted(set().union(*(equity.index for equity in all_equity))))
    equity_frame = pd.concat(
        [equity.reindex(portfolio_index).ffill().bfill().fillna(args.initial_cash) for equity in all_equity],
        axis=1,
        sort=True,
    )
    portfolio_equity = equity_frame.sum(axis=1).rename("PortfolioEquity")
    trades_frame = pd.concat(all_trades, ignore_index=True) if any(not item.empty for item in all_trades) else pd.DataFrame()
    orders_frame = pd.concat(all_orders, ignore_index=True) if any(not item.empty for item in all_orders) else pd.DataFrame()
    drawdowns = (portfolio_equity / portfolio_equity.cummax() - 1).rename("Drawdown")
    monthly = pd.DataFrame({"return": portfolio_equity.resample("ME").last().pct_change(), "drawdown": drawdowns.resample("ME").min()})
    if not trades_frame.empty:
        exits_by_month = pd.to_datetime(trades_frame.loc[trades_frame["Status"] == "Closed", "Exit Timestamp"]).dt.to_period("M").value_counts()
        monthly["closed_trade_count"] = monthly.index.to_period("M").map(exits_by_month).fillna(0).astype(int)
    yearly = pd.DataFrame({"return": portfolio_equity.resample("YE").last().pct_change(), "drawdown": drawdowns.resample("YE").min()})
    portfolio_metrics = calculate_metrics(portfolio_equity, trades_frame, args.risk_free_rate)
    portfolio_metrics["symbol_count"] = len(all_equity)
    metadata = {"status": "COMPLETED", "run_id": run_id, "engine": {"name": "vectorbt", "version": vbt.__version__}, "inputs": {"data_dir": str(args.data_dir), "source_file_count": len(files), "accepted_symbol_count": len(all_equity), "timeframe": "weekly", "parameters": {"supertrend_length": 10, "supertrend_multiplier": 3, "ema_length": 10, "reentry_rule": "Supertrend positive and weekly close above prior week's actual high"}, "initial_capital": args.initial_cash * len(all_equity), "position_sizing": "all available account cash per entry; separate account per symbol"}, "execution": {"signal_timing": "weekly candle close", "fill_timing": "same completed weekly-bar close, explicit close-auction convention", "fixed_fee_rupees_per_order": args.fixed_fee, "slippage": 0.0}, "metrics_conventions": {"return_source": "weekly portfolio equity simple returns", "annualization_factor": WEEKS_PER_YEAR, "risk_free_rate": args.risk_free_rate, "var": "historical weekly 95%, negative denotes loss", "trade_attribution": "closed trade exit timestamp"}, "artifacts": {"portfolio_equity": "portfolio_equity.csv", "trades": "trades.csv", "orders": "orders.csv", "symbol_metrics": "symbol_metrics.csv", "yearly_metrics": "yearly_metrics.csv", "monthly_metrics": "monthly_metrics.csv", "drawdowns": "drawdowns.csv", "rejected_files": "rejected_files.csv"}, "portfolio_summary": portfolio_metrics, "rejected_files": rejected}
    equity_frame.to_csv(output_dir / "symbol_equity.csv")
    portfolio_equity.to_csv(output_dir / "portfolio_equity.csv")
    drawdowns.to_csv(output_dir / "drawdowns.csv")
    trades_frame.to_csv(output_dir / "trades.csv", index=False)
    orders_frame.to_csv(output_dir / "orders.csv", index=False)
    pd.DataFrame(symbol_metrics).to_csv(output_dir / "symbol_metrics.csv", index=False)
    monthly.to_csv(output_dir / "monthly_metrics.csv")
    yearly.to_csv(output_dir / "yearly_metrics.csv")
    pd.DataFrame(rejected).to_csv(output_dir / "rejected_files.csv", index=False)
    (output_dir / "summary.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"status": "COMPLETED", "run_id": run_id, "output_dir": str(output_dir), "portfolio_summary": portfolio_metrics, "rejected_file_count": len(rejected)}, indent=2, default=str))


if __name__ == "__main__":
    main()