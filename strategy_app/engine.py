"""Next-bar backtest engine shared by every strategy (long, short or both).

Order of events inside bar i:
  1. A pending market order (from a signal at bar i-1's close) fills at bar i's
     open, with slippage. A reversal closes the old position and opens the new
     one at the same open. A pending stop-entry order fills if bar i trades
     through its price (at the open if it gaps through).
  2. Protective stop, then profit target. A bar that gaps through a level
     fills at the open. If both are touched in one bar, the stop is assumed
     to come first (conservative).
  3. Time exit / end-of-day, trailing-stop update, mark to market at the close,
     then read bar i's signals and schedule orders for bar i+1.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from indicators import atr as atr_fn


@dataclass
class Settings:
    start_equity: float = 100_000.0
    direction: str = "long"              # "long" | "short" | "both"
    sizing: str = "percent_equity"       # "percent_equity" | "risk_percent"
    percent_equity: float = 100.0
    risk_percent: float = 1.0
    stop: str = "none"                   # "none" | "strategy" | "atr" | "atr_trailing" | "percent"
    stop_atr_mult: float = 2.0
    stop_atr_len: int = 14
    stop_pct: float = 2.0
    target: str = "none"                 # "none" | "strategy" | "percent" | "atr"
    target_pct: float = 4.0
    target_atr_mult: float = 4.0
    max_bars: int = 0                    # 0 = no time exit
    time_exit_at_close: bool = False     # True: the time exit fills at the close of the last bar instead of the next open
    slippage_bps: float = 1.0
    commission_per_share: float = 0.0
    fractional: bool = False
    eod_flat: bool = False
    warmup: int = 0


@dataclass
class Result:
    trades: pd.DataFrame
    equity: pd.Series
    position: pd.Series                  # signed shares held at each bar's close
    stops: pd.Series
    targets: pd.Series
    metrics: dict
    final_state: dict = field(default_factory=dict)
    wanted: pd.Series | None = None      # position (+1/0/-1) the rules want after each bar's close


def _arr(s, idx, fill):
    if s is None:
        return None
    return s.reindex(idx).to_numpy(dtype=float if fill is np.nan else bool, na_value=fill)


def backtest(df: pd.DataFrame, sig, s: Settings) -> Result:
    """Run `sig` (a strategies.base.Signals) over `df` with settings `s`."""
    n = len(df)
    idx = df.index
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    le = _arr(sig.entry, idx, False)
    lx = _arr(sig.exit, idx, False)
    se = _arr(sig.short_entry, idx, False) if sig.short_entry is not None else lx
    sx = _arr(sig.short_exit, idx, False) if sig.short_exit is not None else le
    le_stop = _arr(sig.entry_stop, idx, np.nan)
    se_stop = _arr(sig.short_entry_stop, idx, np.nan)
    st_long = _arr(sig.long_stop, idx, np.nan)
    st_short = _arr(sig.short_stop, idx, np.nan)
    tg_long = _arr(sig.long_target, idx, np.nan)
    tg_short = _arr(sig.short_target, idx, np.nan)
    need_atr = s.stop in ("atr", "atr_trailing") or s.target == "atr"
    a = atr_fn(df, s.stop_atr_len).to_numpy() if need_atr else np.full(n, np.nan)
    allow_long, allow_short = s.direction in ("long", "both"), s.direction in ("short", "both")
    slip = s.slippage_bps / 10_000.0
    session_end = np.zeros(n, dtype=bool)
    if s.eod_flat and n:
        days = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
        session_end[:-1] = days[1:] != days[:-1]

    cash, qty = s.start_equity, 0.0              # qty is signed: >0 long, <0 short
    entry_px = entry_i = stop = target = None
    pending = None                               # target direction for next open: +1 / 0 / -1
    stop_order = None                            # (direction, price) for the next bar
    trades = []
    eq, pos_hist = np.full(n, np.nan), np.zeros(n)
    stop_hist, tgt_hist = np.full(n, np.nan), np.full(n, np.nan)
    wanted = np.zeros(n, int)

    def fill(px, side):                          # side +1 buy, -1 sell
        return px * (1 + slip * side)

    def close(i, raw_px, reason):
        nonlocal cash, qty, entry_px, entry_i, stop, target
        d = 1 if qty > 0 else -1
        px = fill(raw_px, -d)
        cash += qty * px - abs(qty) * s.commission_per_share
        pnl = qty * (px - entry_px) - 2 * abs(qty) * s.commission_per_share
        trades.append({"side": "long" if d > 0 else "short", "entry_time": idx[entry_i], "exit_time": idx[i],
                       "entry_price": entry_px, "exit_price": px, "shares": abs(qty), "pnl": pnl,
                       "return_pct": d * (px / entry_px - 1) * 100, "bars": i - entry_i, "exit_reason": reason})
        qty, entry_px, entry_i, stop, target = 0.0, None, None, None, None

    def open_(i, raw_px, d):
        nonlocal cash, qty, entry_px, entry_i, stop, target
        px = fill(raw_px, d)
        ref = i - 1 if i > 0 else 0
        stop_lvl = None
        if s.stop in ("atr", "atr_trailing") and not np.isnan(a[ref]):
            stop_lvl = px - d * s.stop_atr_mult * a[ref]
        elif s.stop == "percent":
            stop_lvl = px * (1 - d * s.stop_pct / 100)
        elif s.stop == "strategy":
            arr = st_long if d > 0 else st_short
            if arr is not None and not np.isnan(arr[ref]):
                stop_lvl = arr[ref]
        if stop_lvl is not None and (stop_lvl - px) * d >= 0:
            stop_lvl = None                       # a stop on the wrong side of the fill is meaningless
        equity_now = cash + qty * c[ref]
        if s.sizing == "risk_percent" and stop_lvl is not None:
            shares = equity_now * s.risk_percent / 100 / abs(px - stop_lvl)
        else:
            shares = equity_now * s.percent_equity / 100 / px
        shares = min(shares, max(equity_now, 0) / (px + s.commission_per_share))   # no leverage
        shares = shares if s.fractional else float(np.floor(shares))
        if shares <= 0:
            return
        qty, entry_px, entry_i, stop = d * shares, px, i, stop_lvl
        cash -= qty * px + shares * s.commission_per_share
        target = None
        if s.target == "percent":
            target = px * (1 + d * s.target_pct / 100)
        elif s.target == "atr" and not np.isnan(a[ref]):
            target = px + d * s.target_atr_mult * a[ref]
        elif s.target == "strategy":
            arr = tg_long if d > 0 else tg_short
            if arr is not None and not np.isnan(arr[ref]):
                target = arr[ref]

    for i in range(n):
        # 1) orders at / after the open
        if pending is not None:
            cur = int(np.sign(qty))
            if cur != pending:
                if qty != 0:
                    close(i, o[i], "signal")
                if pending != 0:
                    open_(i, o[i], pending)
        elif stop_order is not None and qty == 0:
            d, lvl = stop_order
            if d > 0 and h[i] >= lvl:
                open_(i, max(o[i], lvl), 1)
            elif d < 0 and l[i] <= lvl:
                open_(i, min(o[i], lvl), -1)
        pending, stop_order = None, None

        # 2) stop, then target
        if qty > 0:
            if stop is not None and l[i] <= stop:
                close(i, min(o[i], stop), "stop")
            elif target is not None and h[i] >= target:
                close(i, max(o[i], target), "target")
        elif qty < 0:
            if stop is not None and h[i] >= stop:
                close(i, max(o[i], stop), "stop")
            elif target is not None and l[i] <= target:
                close(i, min(o[i], target), "target")

        # 3) session end, time exit, trailing, mark to market, schedule
        if qty != 0 and s.max_bars and s.time_exit_at_close and i - entry_i + 1 >= s.max_bars:
            close(i, c[i], "time")
        if qty != 0 and session_end[i]:
            close(i, c[i], "end of day")
        if qty != 0:
            d = 1 if qty > 0 else -1
            if s.stop == "atr_trailing" and not np.isnan(a[i]):
                new = c[i] - d * s.stop_atr_mult * a[i]
                stop = new if stop is None else (max(stop, new) if d > 0 else min(stop, new))
            elif s.stop == "strategy":
                arr = st_long if d > 0 else st_short
                if arr is not None and not np.isnan(arr[i]):
                    stop = arr[i] if stop is None else (max(stop, arr[i]) if d > 0 else min(stop, arr[i]))
        eq[i] = cash + qty * c[i]
        pos_hist[i] = qty
        stop_hist[i] = stop if stop is not None else np.nan
        tgt_hist[i] = target if target is not None else np.nan
        wanted[i] = np.sign(qty)
        if i < s.warmup:
            continue
        if qty > 0:
            if allow_short and se[i]:
                pending = -1
            elif lx[i] or (s.max_bars and not s.time_exit_at_close and i - entry_i + 1 >= s.max_bars):
                pending = 0
        elif qty < 0:
            if allow_long and le[i]:
                pending = 1
            elif sx[i] or (s.max_bars and not s.time_exit_at_close and i - entry_i + 1 >= s.max_bars):
                pending = 0
        elif not (s.eod_flat and session_end[i]):
            if allow_long and le[i]:
                if le_stop is not None and not np.isnan(le_stop[i]):
                    stop_order = (1, le_stop[i])
                else:
                    pending = 1
            elif allow_short and se[i]:
                if se_stop is not None and not np.isnan(se_stop[i]):
                    stop_order = (-1, se_stop[i])
                else:
                    pending = -1
        if pending is not None:
            wanted[i] = pending

    open_trade = None
    if qty != 0:
        open_trade = {"side": "long" if qty > 0 else "short", "entry_time": idx[entry_i],
                      "entry_price": entry_px, "shares": abs(qty), "last_price": c[-1],
                      "unrealized_pnl": qty * (c[-1] - entry_px), "stop": stop, "target": target}
    cur = int(np.sign(qty))
    trades_df = pd.DataFrame(trades)
    equity = pd.Series(eq, index=idx, name="equity")
    result = Result(trades=trades_df, equity=equity, position=pd.Series(pos_hist, index=idx),
                    stops=pd.Series(stop_hist, index=idx), targets=pd.Series(tgt_hist, index=idx), metrics={},
                    wanted=pd.Series(wanted, index=idx),
                    final_state={"position": cur, "target": pending if pending is not None else cur,
                                 "pending": pending, "stop_order": stop_order, "open_trade": open_trade,
                                 "stop": stop, "take_profit": target})
    result.metrics = metrics(trades_df, equity, df["close"], s, open_trade)
    return result


def metrics(trades: pd.DataFrame, equity: pd.Series, close: pd.Series, s: Settings, open_trade=None) -> dict:
    eq = equity.dropna()
    if eq.empty:
        return {}
    start, end = s.start_equity, eq.iloc[-1]
    days = max((eq.index[-1] - eq.index[0]).total_seconds() / 86400, 1e-9)
    daily = eq.groupby((eq.index.tz_localize(None) if eq.index.tz is not None else eq.index).normalize()).last()
    rets = daily.pct_change().dropna()
    downside = np.sqrt((np.minimum(rets, 0) ** 2).mean()) if len(rets) else 0
    dd = (eq / eq.cummax() - 1).min() * 100
    w = s.warmup if s.warmup < len(close) else 0
    m = {
        "Final equity": end,
        "Total return %": (end / start - 1) * 100,
        "CAGR %": ((end / start) ** (365.25 / days) - 1) * 100 if days >= 30 and end > 0 else np.nan,
        "Buy & hold %": (close.iloc[-1] / close.iloc[w] - 1) * 100,
        "Max drawdown %": dd,
        "Sharpe": rets.mean() / rets.std() * np.sqrt(252) if len(rets) > 1 and rets.std() > 0 else np.nan,
        "Sortino": rets.mean() / downside * np.sqrt(252) if downside > 0 else np.nan,
        "Avg day %": rets.mean() * 100 if len(rets) else np.nan,
        "Positive days %": (rets > 0).mean() * 100 if len(rets) else np.nan,
        "Negative days %": (rets < 0).mean() * 100 if len(rets) else np.nan,
        "Trades": len(trades),
    }
    if len(trades):
        wins, losses = trades[trades.pnl > 0], trades[trades.pnl <= 0]
        m.update({
            "Win rate %": len(wins) / len(trades) * 100,
            "Profit factor": wins.pnl.sum() / abs(losses.pnl.sum()) if losses.pnl.sum() != 0 else np.inf,
            "Avg win $": wins.pnl.mean() if len(wins) else 0.0,
            "Avg loss $": losses.pnl.mean() if len(losses) else 0.0,
            "Avg bars held": trades.bars.mean(),
        })
        if (trades.side == "short").any():
            m["Long / short trades"] = f"{(trades.side == 'long').sum()} / {(trades.side == 'short').sum()}"
    m["Open position"] = open_trade["side"] if open_trade else "none"
    return m
