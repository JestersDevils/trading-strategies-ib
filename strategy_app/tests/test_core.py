"""Core checks: no look-ahead in any strategy or preset, engine fill rules, every plugin runs.

Run:  python strategy_app/tests/test_core.py   (or pytest)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from engine import Settings, backtest          # noqa: E402
from strategies import REGISTRY, Signals       # noqa: E402


def bars(n=1500, seed=3, intraday=False):
    rng = np.random.default_rng(seed)
    if intraday:
        days = pd.bdate_range("2024-01-02", periods=n // 26 + 1)
        idx = pd.DatetimeIndex([d + pd.Timedelta(minutes=570 + 15 * k) for d in days for k in range(26)])[:n]
        idx = idx.tz_localize("America/New_York")
        sc = 0.25
    else:
        idx = pd.date_range("2016-01-01", periods=n, freq="B", tz="America/New_York")
        sc = 1.0
    r = rng.normal(0.0004 * sc, 0.013 * sc, n) + 0.004 * sc * np.sin(np.arange(n) / 50)
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.003 * sc, n))
    w = np.abs(rng.normal(0, 0.007 * sc, n)) * c
    v = rng.integers(100_000, 1_000_000, n).astype(float)
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + w, "low": np.minimum(o, c) - w,
                         "close": c, "volume": v}, index=idx)


def settings_for(strat, p, **kw):
    d = "both" if strat.native_short else "long"
    if strat.default_direction == "short":
        d = "short"
    return Settings(warmup=strat.warmup(p), direction=d, **{**strat.exits(p), **kw})


def test_every_strategy_runs_and_trades():
    daily, intra = bars(2000), bars(3000, intraday=True)
    for name, strat in REGISTRY.items():
        df = intra if strat.intraday_only else daily
        p = {**strat.defaults(), **strat.test_params}
        sig = strat.run(df, **p)
        res = backtest(df, sig, settings_for(strat, p))
        assert len(sig.entry) == len(df), name
        assert res.equity.notna().all(), name
        assert len(res.trades) > 0, f"{name} produced no trades on synthetic data"


def _same(a, b, n):
    if a is None or b is None:
        return a is None and b is None
    x, y = a.to_numpy(), b.iloc[:n].to_numpy()
    if x.dtype == bool:
        return np.array_equal(x, y)
    return np.allclose(x, y, equal_nan=True, rtol=1e-9, atol=1e-9)


SIGNAL_FIELDS = ("entry", "exit", "short_entry", "short_exit", "entry_stop", "short_entry_stop",
                 "long_stop", "short_stop", "long_target", "short_target")


def test_no_lookahead():
    """Signals up to bar t must not change when bars after t are added (defaults and every preset)."""
    cases = [(bars(900), 600), (bars(1600, intraday=True), 1100)]
    for name, strat in REGISTRY.items():
        param_sets = [strat.defaults()] + [{**strat.defaults(), **v} for v in strat.presets.values()]
        if strat.test_params:
            param_sets.append({**strat.defaults(), **strat.test_params})
        for p in param_sets:
            for full, cut in cases:
                if strat.intraday_only and full.index[1] - full.index[0] > pd.Timedelta(hours=1):
                    continue
                a, b = strat.run(full.iloc[:cut], **p), strat.run(full, **p)
                for f in SIGNAL_FIELDS:
                    assert _same(getattr(a, f), getattr(b, f), cut), f"{name} {p}: '{f}' depends on future bars"


def _toy(opens, lows, closes, highs=None):
    idx = pd.date_range("2024-01-01", periods=len(opens), freq="B", tz="America/New_York")
    highs = np.maximum(opens, closes) + 0.5 if highs is None else highs
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes}, index=idx)


def _sig(df, entry=(), exit=(), short_entry=None, short_exit=None, **kw):
    mk = lambda ix: pd.Series(np.isin(np.arange(len(df)), list(ix)), index=df.index)
    return Signals(entry=mk(entry), exit=mk(exit),
                   short_entry=None if short_entry is None else mk(short_entry),
                   short_exit=None if short_exit is None else mk(short_exit), **kw)


def test_next_open_fill_and_cash_cap():
    df = _toy([10, 11, 12, 13], [9, 10, 11, 12], [10.5, 11.5, 12.5, 13.5])
    r = backtest(df, _sig(df, entry=[0], exit=[2]), Settings(start_equity=1000, slippage_bps=0))
    t = r.trades.iloc[0]
    assert t.entry_price == 11 and t.exit_price == 13          # signal at close -> next open
    assert t.shares == 90                                      # floor(1000 / 11), never exceeds cash
    assert r.equity.min() > 0


def test_gap_through_stop_fills_at_open():
    n = 30
    opens = np.full(n, 100.0); closes = np.full(n, 100.0); lows = np.full(n, 99.0)
    opens[n - 2], lows[n - 2], closes[n - 2] = 80.0, 79.0, 81.0
    df = _toy(opens, lows, closes)
    r = backtest(df, _sig(df, entry=[n - 4]), Settings(stop="atr", stop_atr_mult=2, stop_atr_len=5, slippage_bps=0))
    t = r.trades.iloc[0]
    assert t.exit_reason == "stop" and t.exit_price == 80.0     # gap: filled at the open, not the stop


def test_short_trade_and_reversal():
    # prices fall 100 -> 90 then rise; short at bar 1 open, reverse to long at bar 4 open
    o = np.array([100, 100, 98, 95, 90, 92, 95, 99.0])
    df = _toy(o, o - 1, o)
    sig = _sig(df, entry=[3], exit=[], short_entry=[0], short_exit=[3])
    r = backtest(df, sig, Settings(start_equity=10_000, direction="both", slippage_bps=0))
    s, l = r.trades.iloc[0], r.final_state["open_trade"]
    assert s.side == "short" and s.entry_price == 100 and s.exit_price == 90 and s.pnl > 0
    assert l["side"] == "long" and l["entry_price"] == 90
    assert r.final_state["position"] == 1


def test_short_stop_gap_and_target():
    o = np.array([100, 100, 100, 110, 100.0])
    h = np.array([101, 101, 101, 112, 101.0])
    df = _toy(o, o - 1, o, highs=h)
    r = backtest(df, _sig(df, short_entry=[0], short_exit=[]), Settings(direction="short", stop="percent",
                                                                       stop_pct=5, slippage_bps=0))
    assert r.trades.iloc[0].exit_reason == "stop" and r.trades.iloc[0].exit_price == 110   # gapped above 105
    o2 = np.array([100, 100, 99, 97, 96.0])
    df2 = _toy(o2, o2 - 3, o2)
    r2 = backtest(df2, _sig(df2, short_entry=[0], short_exit=[]), Settings(direction="short", target="percent",
                                                                          target_pct=2, slippage_bps=0))
    assert r2.trades.iloc[0].exit_reason == "target" and abs(r2.trades.iloc[0].exit_price - 98) < 1e-9


def test_stop_entry_order():
    o = np.array([100, 100, 100, 100, 100.0])
    h = np.array([100.5, 100.5, 103, 100.5, 100.5])
    df = _toy(o, o - 1, o, highs=h)
    stop_px = pd.Series([np.nan, 102.0, np.nan, np.nan, np.nan], index=df.index)
    sig = _sig(df, entry=[1], exit=[3], entry_stop=stop_px)
    r = backtest(df, sig, Settings(slippage_bps=0))
    t = r.trades.iloc[0]
    assert t.entry_price == 102.0 and t.entry_time == df.index[2]       # filled intrabar at the stop level
    # not triggered when the next bar never reaches the level
    df2 = df.copy(); df2.loc[df2.index[2], "high"] = 101.0
    assert len(backtest(df2, sig, Settings(slippage_bps=0)).trades) == 0


def test_time_exit():
    o = np.arange(100, 110, dtype=float)
    df = _toy(o, o - 1, o + 0.5)
    r = backtest(df, _sig(df, entry=[0]), Settings(max_bars=3, slippage_bps=0))
    assert r.trades.iloc[0].bars == 3
    r2 = backtest(df, _sig(df, entry=[0]), Settings(max_bars=1, time_exit_at_close=True, slippage_bps=0))
    t = r2.trades.iloc[0]
    assert t.exit_reason == "time" and t.exit_price == df.close.iloc[1] and t.bars == 0


def test_zigzag_fix_produces_entries():
    df = bars(2000, seed=0)
    sig = REGISTRY["ZigZag breakout"].run(df)
    assert sig.entry.sum() > 10


def test_no_keys_in_committed_settings():
    """The IB account belongs only in settings.toml, which git ignores."""
    import settings
    text = settings.TEMPLATE
    assert 'account = "{account}"' in text
    example = (Path(settings.__file__).parent / "settings.example.toml").read_text(encoding="utf-8")
    assert 'account = ""' in example and "port = 7497" in example
    ignored = (Path(settings.__file__).parents[1] / ".gitignore").read_text(encoding="utf-8")
    assert "strategy_app/settings.toml" in ignored


def test_combine_rules():
    from combine import active, normalise
    on, off = np.zeros(10, bool), np.zeros(10, bool)
    on[2] = True
    assert list(np.flatnonzero(active(on, off, 3))) == [2, 3, 4, 5]
    off[4] = True
    assert list(np.flatnonzero(active(on, off, 3))) == [2, 3]            # an exit cancels the waiting signal
    o = np.full(5, 100.0)
    df = _toy(o, o - 1, o, highs=np.array([100.5, 100.5, 103, 100.5, 100.5]))
    lv = pd.Series([np.nan, 102.0, np.nan, 102.0, np.nan], index=df.index)
    n = normalise(_sig(df, entry=[1, 3], exit=[], entry_stop=lv), df)
    assert list(np.flatnonzero(n["le"])) == [2]                          # counts only once the level is reached


def test_combined_trades_only_when_both_agree():
    """Every combined entry needs a recent entry from both, for each mode, and nothing may use future bars."""
    import combine as cb
    df = bars(1500)
    daily = [s for s in REGISTRY.values() if not s.intraday_only]
    pairs = list(zip(daily, daily[7:] + daily[:7]))
    trades = 0
    for a, b in pairs:
        c = cb.Combined(a, b)
        for mode in cb.MODES:
            for ex in (cb.EXIT_EITHER, cb.EXIT_BOTH):
                p = {"a": a.defaults(), "b": b.defaults(), "mode": mode, "window": 5, "exit_when": ex,
                     "stops_from": "First strategy"}
                full, part = c.run(df, **p), c.run(df.iloc[:1000], **p)
                for f in SIGNAL_FIELDS:
                    assert _same(getattr(part, f), getattr(full, f), 1000), f"{c.name} {mode}: {f} depends on future bars"
                if mode == cb.SIGNALS:
                    for s, q in c.pairs(p):
                        n = cb.normalise(s.run(df, **q), df)
                        for mine, theirs in (("entry", "le"), ("short_entry", "se")):
                            near = pd.Series(n[theirs]).rolling(6, min_periods=1).max().to_numpy(bool)
                            assert near[getattr(full, mine).to_numpy()].all(), c.name
                trades += len(backtest(df, full, Settings(warmup=c.warmup(p), direction="both", **c.exits(p))).trades)
    assert trades > 100


if __name__ == "__main__":
    for fn in [v for k, v in dict(globals()).items() if k.startswith("test_")]:
        fn()
        print("PASS", fn.__name__)
