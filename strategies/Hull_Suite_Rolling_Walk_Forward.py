"""Rolling walk-forward validation for the daily Hull Suite strategy.

Each fold selects parameters only from its trailing training bars. The selected
parameters are frozen before evaluating the subsequent test bars. Test windows
can overlap for persistence diagnostics, but only each fold's next `step_bars`
is used in the non-overlapping live decision path.

The ATR rule is intentionally the same dynamic Hull-minus-ATR indicator stop
as Hull_Suite_Strategy.py. It is not a ratcheting trailing stop.
"""

from __future__ import annotations

import itertools
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import vectorbt as vbt

from Hull_Suite_Strategy import (
    ATR_STOP_MULTS,
    ATR_STOP_PERIODS,
    BEES_DIR,
    FIXED_FEE_PER_ORDER,
    HULL_LENGTHS,
    HULL_VARIATIONS,
    INIT_CASH,
    NSE_TRADING_DAYS_PER_YEAR,
    OUTPUT_FLOAT_FORMAT,
    build_signals,
    composite_score,
    discover_bees_symbols,
    load_daily,
    portfolio_metrics,
)


OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'hull_suite_walk_forward_outputs')
INDIVIDUAL_OUTPUT_DIR = os.path.join(OUTPUT_DIR, 'individual_etfs')
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(INDIVIDUAL_OUTPUT_DIR, exist_ok=True)


@dataclass(frozen=True)
class WalkForwardSchedule:
    name: str
    train_bars: int
    test_bars: int
    step_bars: int


# step_bars < test_bars intentionally creates overlapping diagnostic tests.
# Only the first step_bars form the non-overlapping live re-optimization path.
SCHEDULES = (
    WalkForwardSchedule('short_1y_3m_step1m', train_bars=252, test_bars=63, step_bars=21),
    WalkForwardSchedule('medium_2y_6m_step2m', train_bars=504, test_bars=126, step_bars=42),
    WalkForwardSchedule('long_3y_6m_step3m', train_bars=756, test_bars=126, step_bars=63),
)

PARAMETER_GRID = (
    [(variation, length, 14, 0.0) for variation, length in itertools.product(HULL_VARIATIONS, HULL_LENGTHS)]
    + list(itertools.product(HULL_VARIATIONS, HULL_LENGTHS, ATR_STOP_PERIODS, ATR_STOP_MULTS))
)


def build_signal_cache(daily: pd.DataFrame) -> dict[tuple[str, int, int, float], dict[str, pd.Series]]:
    """Build causal full-history indicators once for every candidate."""
    return {
        (variation, length, stop_period, stop_mult): build_signals(
            daily, variation, length, stop_period, stop_mult
        )
        for variation, length, stop_period, stop_mult in PARAMETER_GRID
    }


def run_interval(
    daily: pd.DataFrame,
    signals: dict[str, pd.Series],
    test_start: int,
    test_end: int,
) -> vbt.Portfolio:
    """Run a flat-start OOS window using only signal values known before each bar."""
    test_data = daily.iloc[test_start:test_end]

    # A close signal at t becomes actionable at the next day's open (t + 1).
    entries = signals['long_entry'].shift(1, fill_value=False).iloc[test_start:test_end]
    scheduled_exits = signals['long_exit'].shift(1, fill_value=False).iloc[test_start:test_end]
    execution_price = test_data['Open'].copy()
    exits = scheduled_exits.copy()

    stop_level = signals.get('stop_level')
    if stop_level is not None:
        previous_stop = stop_level.shift(1).iloc[test_start:test_end]
        stop_hit = test_data['Low'].le(previous_stop) & previous_stop.notna()
        # An exit known before the open cannot be replaced by a later stop hit.
        stop_hit &= ~scheduled_exits
        execution_price = execution_price.where(~stop_hit, np.minimum(test_data['Open'], previous_stop))
        exits |= stop_hit.fillna(False)

    return vbt.Portfolio.from_signals(
        test_data['Close'],
        entries=entries,
        exits=exits,
        price=execution_price,
        open=test_data['Open'],
        high=test_data['High'],
        low=test_data['Low'],
        init_cash=INIT_CASH,
        fixed_fees=FIXED_FEE_PER_ORDER,
        freq='1D',
        size_granularity=1,
    )


def run_interval_grid(
    daily: pd.DataFrame,
    signal_cache: dict[tuple[str, int, int, float], dict[str, pd.Series]],
    start: int,
    end: int,
) -> vbt.Portfolio:
    """Evaluate every configuration in one VectorBT portfolio, one column per candidate."""
    test_data = daily.iloc[start:end]
    entry_columns = []
    exit_columns = []
    price_columns = []

    for candidate in PARAMETER_GRID:
        signals = signal_cache[candidate]
        scheduled_exits = signals['long_exit'].shift(1, fill_value=False).iloc[start:end]
        execution_price = test_data['Open'].copy()
        exits = scheduled_exits.copy()

        stop_level = signals.get('stop_level')
        if stop_level is not None:
            previous_stop = stop_level.shift(1).iloc[start:end]
            stop_hit = test_data['Low'].le(previous_stop) & previous_stop.notna()
            stop_hit &= ~scheduled_exits
            execution_price = execution_price.where(~stop_hit, np.minimum(test_data['Open'], previous_stop))
            exits |= stop_hit.fillna(False)

        entry_columns.append(signals['long_entry'].shift(1, fill_value=False).iloc[start:end])
        exit_columns.append(exits)
        price_columns.append(execution_price)

    columns = pd.RangeIndex(len(PARAMETER_GRID))
    entries = pd.concat(entry_columns, axis=1, keys=columns)
    exits = pd.concat(exit_columns, axis=1, keys=columns)
    prices = pd.concat(price_columns, axis=1, keys=columns)
    closes = pd.concat([test_data['Close']] * len(PARAMETER_GRID), axis=1, keys=columns)

    return vbt.Portfolio.from_signals(
        closes,
        entries=entries,
        exits=exits,
        price=prices,
        open=pd.concat([test_data['Open']] * len(PARAMETER_GRID), axis=1, keys=columns),
        high=pd.concat([test_data['High']] * len(PARAMETER_GRID), axis=1, keys=columns),
        low=pd.concat([test_data['Low']] * len(PARAMETER_GRID), axis=1, keys=columns),
        init_cash=INIT_CASH,
        fixed_fees=FIXED_FEE_PER_ORDER,
        freq='1D',
        size_granularity=1,
    )


def grid_metrics(portfolio: vbt.Portfolio, year_freq: pd.Timedelta) -> pd.DataFrame:
    """Return portfolio metrics for all candidate columns without per-column record extraction."""
    trades = portfolio.trades
    return pd.DataFrame({
        'total_return_pct': portfolio.total_return() * 100,
        'cagr_pct': portfolio.annualized_return(year_freq=year_freq) * 100,
        'sharpe_ratio': portfolio.sharpe_ratio(year_freq=year_freq),
        'max_drawdown_pct': portfolio.max_drawdown() * 100,
        'num_trades': trades.count(),
        'win_rate_pct': trades.win_rate() * 100,
    })


def select_training_parameters(
    daily: pd.DataFrame,
    signal_cache: dict[tuple[str, int, int, float], dict[str, pd.Series]],
    train_start: int,
    train_end: int,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Evaluate the fixed grid on training data and return its deterministic winner."""
    year_freq = pd.Timedelta(days=NSE_TRADING_DAYS_PER_YEAR)
    portfolio = run_interval_grid(daily, signal_cache, train_start, train_end)
    candidates = pd.DataFrame(PARAMETER_GRID, columns=[
        'Hull_Variation', 'Hull_Length', 'ATR_Stop_Period', 'ATR_Stop_Mult'
    ]).join(grid_metrics(portfolio, year_freq).reset_index(drop=True))
    eligible = candidates[np.isfinite(candidates['sharpe_ratio']) & (candidates['num_trades'] > 0)].copy()
    if eligible.empty:
        raise ValueError('No eligible parameter combination in this training window.')

    eligible['train_composite_score'] = eligible.apply(composite_score, axis=1)
    winner = eligible.sort_values(
        ['train_composite_score', 'sharpe_ratio', 'num_trades'],
        ascending=[False, False, False],
        kind='stable',
    ).iloc[0]
    return winner.to_dict(), candidates


def run_schedule(
    symbol: str,
    daily: pd.DataFrame,
    schedule: WalkForwardSchedule,
    signal_cache: dict[tuple[str, int, int, float], dict[str, pd.Series]],
) -> tuple[list[dict[str, object]], list[pd.DataFrame]]:
    fold_rows: list[dict[str, object]] = []
    candidate_frames: list[pd.DataFrame] = []
    year_freq = pd.Timedelta(days=NSE_TRADING_DAYS_PER_YEAR)

    fold_number = 0
    for test_start in range(schedule.train_bars, len(daily), schedule.step_bars):
        test_end = min(test_start + schedule.test_bars, len(daily))
        if test_end - test_start < schedule.step_bars:
            break

        train_start = test_start - schedule.train_bars
        train_data = daily.iloc[train_start:test_start]
        winner, candidates = select_training_parameters(daily, signal_cache, train_start, test_start)
        candidates.insert(0, 'Fold', fold_number)
        candidates.insert(0, 'Schedule', schedule.name)
        candidates.insert(0, 'Symbol', symbol)
        candidate_frames.append(candidates)

        signals = signal_cache[(
            str(winner['Hull_Variation']), int(winner['Hull_Length']),
            int(winner['ATR_Stop_Period']), float(winner['ATR_Stop_Mult']),
        )]
        portfolio = run_interval(
            daily, signals, test_start, test_end,
        )
        oos_metrics = portfolio_metrics(portfolio, year_freq)

        decision_end = min(test_start + schedule.step_bars, test_end)
        decision_portfolio = run_interval(
            daily, signals, test_start, decision_end,
        )
        decision_metrics = portfolio_metrics(decision_portfolio, year_freq)

        fold_rows.append({
            'Symbol': symbol,
            'Schedule': schedule.name,
            'Fold': fold_number,
            'Train_Start': train_data.index[0],
            'Train_End': train_data.index[-1],
            'Test_Start': daily.index[test_start],
            'Test_End': daily.index[test_end - 1],
            'Decision_End': daily.index[decision_end - 1],
            'Hull_Variation': winner['Hull_Variation'],
            'Hull_Length': winner['Hull_Length'],
            'ATR_Stop_Period': winner['ATR_Stop_Period'],
            'ATR_Stop_Mult': winner['ATR_Stop_Mult'],
            'train_composite_score': winner['train_composite_score'],
            **{f'test_{name}': value for name, value in oos_metrics.items()},
            **{f'decision_{name}': value for name, value in decision_metrics.items()},
        })
        fold_number += 1

    return fold_rows, candidate_frames


def latest_training_selection(
    symbol: str,
    daily: pd.DataFrame,
    schedule: WalkForwardSchedule,
    signal_cache: dict[tuple[str, int, int, float], dict[str, pd.Series]],
) -> dict[str, object]:
    """Choose parameters from the latest trailing training period without looking ahead."""
    train_start = len(daily) - schedule.train_bars
    train_data = daily.iloc[train_start:]
    winner, _ = select_training_parameters(daily, signal_cache, train_start, len(daily))
    return {
        'Symbol': symbol,
        'Schedule': schedule.name,
        'Train_Start': train_data.index[0],
        'Train_End': train_data.index[-1],
        'Hull_Variation': winner['Hull_Variation'],
        'Hull_Length': winner['Hull_Length'],
        'ATR_Stop_Period': winner['ATR_Stop_Period'],
        'ATR_Stop_Mult': winner['ATR_Stop_Mult'],
        'train_composite_score': winner['train_composite_score'],
    }


def write_individual_etf_reports(
    folds: pd.DataFrame,
    latest: pd.DataFrame,
    stability: pd.DataFrame,
) -> pd.DataFrame:
    """Export self-contained walk-forward evidence for every ETF and schedule."""
    summary_folds = folds.replace([np.inf, -np.inf], np.nan)
    individual_summary = summary_folds.groupby(['Symbol', 'Schedule']).agg(
        folds=('Fold', 'count'),
        train_start=('Train_Start', 'min'),
        train_end=('Train_End', 'max'),
        decision_start=('Test_Start', 'min'),
        decision_end=('Decision_End', 'max'),
        mean_test_return_pct=('test_total_return_pct', 'mean'),
        mean_test_sharpe=('test_sharpe_ratio', 'mean'),
        mean_test_max_drawdown_pct=('test_max_drawdown_pct', 'mean'),
        mean_decision_return_pct=('decision_total_return_pct', 'mean'),
        median_decision_return_pct=('decision_total_return_pct', 'median'),
        mean_decision_sharpe=('decision_sharpe_ratio', 'mean'),
        mean_decision_max_drawdown_pct=('decision_max_drawdown_pct', 'mean'),
        positive_decision_windows_pct=(
            'decision_total_return_pct', lambda values: (values > 0).mean() * 100
        ),
        mean_decision_trade_count=('decision_num_trades', 'mean'),
        mean_decision_win_rate_pct=('decision_win_rate_pct', 'mean'),
    ).reset_index()

    for symbol in folds['Symbol'].unique():
        symbol_dir = os.path.join(INDIVIDUAL_OUTPUT_DIR, symbol)
        os.makedirs(symbol_dir, exist_ok=True)
        symbol_folds = folds[folds['Symbol'].eq(symbol)].copy()
        symbol_summary = individual_summary[individual_summary['Symbol'].eq(symbol)].copy()
        symbol_latest = latest[latest['Symbol'].eq(symbol)].copy()
        symbol_stability = stability[stability['Symbol'].eq(symbol)].copy()

        symbol_folds.to_csv(
            os.path.join(symbol_dir, 'walk_forward_folds.csv'),
            index=False,
            float_format=OUTPUT_FLOAT_FORMAT,
        )
        symbol_summary.to_csv(
            os.path.join(symbol_dir, 'walk_forward_metrics.csv'),
            index=False,
            float_format=OUTPUT_FLOAT_FORMAT,
        )
        symbol_latest.to_csv(
            os.path.join(symbol_dir, 'latest_train_selection.csv'),
            index=False,
            float_format=OUTPUT_FLOAT_FORMAT,
        )
        symbol_stability.to_csv(
            os.path.join(symbol_dir, 'parameter_stability.csv'),
            index=False,
            float_format=OUTPUT_FLOAT_FORMAT,
        )

    return individual_summary


def main() -> None:
    symbols = discover_bees_symbols(BEES_DIR)
    if not symbols:
        print('No *BEES symbols with daily data found under', BEES_DIR)
        return

    all_folds: list[dict[str, object]] = []
    all_candidates: list[pd.DataFrame] = []
    latest_rows: list[dict[str, object]] = []

    for symbol, csv_path in symbols:
        daily = load_daily(csv_path)
        signal_cache = build_signal_cache(daily)
        print(f'Processing {symbol}: {len(daily)} daily bars from {daily.index[0].date()} to {daily.index[-1].date()}')
        for schedule in SCHEDULES:
            if len(daily) < schedule.train_bars + schedule.step_bars:
                print(f'  Skipping {schedule.name}: insufficient bars')
                continue
            fold_rows, candidate_frames = run_schedule(symbol, daily, schedule, signal_cache)
            all_folds.extend(fold_rows)
            all_candidates.extend(candidate_frames)
            latest_rows.append(latest_training_selection(symbol, daily, schedule, signal_cache))
            print(f'  {schedule.name}: {len(fold_rows)} folds')

    if not all_folds:
        print('No walk-forward folds were generated.')
        return

    folds = pd.DataFrame(all_folds)
    candidates = pd.concat(all_candidates, ignore_index=True)
    latest = pd.DataFrame(latest_rows)

    folds.to_csv(os.path.join(OUTPUT_DIR, 'hull_suite_walk_forward_folds.csv'), index=False, float_format=OUTPUT_FLOAT_FORMAT)
    candidates.to_csv(os.path.join(OUTPUT_DIR, 'hull_suite_walk_forward_train_candidates.csv'), index=False, float_format=OUTPUT_FLOAT_FORMAT)
    latest.to_csv(os.path.join(OUTPUT_DIR, 'hull_suite_walk_forward_latest_train_selection.csv'), index=False, float_format=OUTPUT_FLOAT_FORMAT)

    summary_folds = folds.replace([np.inf, -np.inf], np.nan)
    summary = summary_folds.groupby('Schedule').agg(
        symbols=('Symbol', 'nunique'),
        folds=('Fold', 'count'),
        mean_test_sharpe=('test_sharpe_ratio', 'mean'),
        mean_test_return_pct=('test_total_return_pct', 'mean'),
        mean_test_max_drawdown_pct=('test_max_drawdown_pct', 'mean'),
        mean_decision_return_pct=('decision_total_return_pct', 'mean'),
        median_decision_return_pct=('decision_total_return_pct', 'median'),
        mean_decision_sharpe=('decision_sharpe_ratio', 'mean'),
        mean_decision_max_drawdown_pct=('decision_max_drawdown_pct', 'mean'),
        positive_decision_windows=('decision_total_return_pct', lambda values: (values > 0).mean() * 100),
    ).reset_index()
    summary.to_csv(os.path.join(OUTPUT_DIR, 'hull_suite_walk_forward_schedule_summary.csv'), index=False, float_format=OUTPUT_FLOAT_FORMAT)

    stability = folds.groupby([
        'Symbol', 'Schedule', 'Hull_Variation', 'Hull_Length', 'ATR_Stop_Period', 'ATR_Stop_Mult'
    ]).size().reset_index(name='selection_count').sort_values(
        ['Symbol', 'Schedule', 'selection_count'], ascending=[True, True, False], kind='stable'
    )
    stability.to_csv(os.path.join(OUTPUT_DIR, 'hull_suite_walk_forward_parameter_stability.csv'), index=False)
    individual_summary = write_individual_etf_reports(folds, latest, stability)
    individual_summary.to_csv(
        os.path.join(OUTPUT_DIR, 'hull_suite_walk_forward_individual_metrics.csv'),
        index=False,
        float_format=OUTPUT_FLOAT_FORMAT,
    )

    print('\nWalk-forward outputs saved to', OUTPUT_DIR)
    print('Individual ETF reports saved to', INDIVIDUAL_OUTPUT_DIR)
    print('Overlapping test windows are diagnostics only; use decision_* columns for the re-optimization path.')
    print(summary.to_string(index=False, float_format=OUTPUT_FLOAT_FORMAT))


if __name__ == '__main__':
    main()