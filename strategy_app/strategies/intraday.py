"""Intraday session strategies and candlestick patterns.

These were written for NSE index futures in points. Point values are
converted to % of price so they work on any US stock.
"""
import numpy as np
import pandas as pd

from indicators import prior_day_levels, session_info
from strategies.base import Param, Signals, Strategy, register

H_OR = "Length of the opening range, from the 9:30 ET open. Breakouts only count after it has finished."
H_EXIT_T = "Close any open trade on the first bar at or after this time (ET, HHMM). 1545 = 15 minutes before the close."


def _opening_range(df, or_minutes):
    si = session_info(df.index)
    start = 9 * 60 + 30
    in_or = (si.minute >= start) & (si.minute < start + or_minutes)
    g = df.where(in_or).groupby(si.day)
    hi = g.high.transform("max")
    lo = g.low.transform("min")
    done = si.minute >= start + or_minutes              # opening range finished (known after its last bar)
    return si, hi.where(done), lo.where(done)


def _first_per_day(mask, day):
    """Keep only the first True of each day."""
    csum = mask.astype(int).groupby(day).cumsum()
    return mask & (csum == 1)


def _hhmm(v):
    v = int(v)
    return (v // 100) * 60 + v % 100


@register
class OpeningRangeBreakout(Strategy):
    name = "Opening range breakout"
    category = "Intraday"
    source = "BankNIFTY_ORB.py"
    description = ("Intraday only. After the opening range, the first close above its high buys (the first close below "
                   "its low shorts); one trade per day. The stop is the other side of the range, and the trade is closed "
                   "at the exit time.")
    native_short = True
    default_direction = "both"
    default_exits = {"stop": "strategy"}
    intraday_only = True
    params = [Param("or_minutes", 15, "Opening range (minutes)", 1, 240, 1, help=H_OR),
              Param("exit_time", 1545, "Time exit (HHMM ET)", 935, 1600, 5, help=H_EXIT_T)]

    def warmup(self, p):
        return 2

    def generate(self, df, or_minutes, exit_time):
        si, orh, orl = _opening_range(df, int(or_minutes))
        t_exit = si.minute >= _hhmm(exit_time)
        brk_up, brk_dn = (df.close > orh) & ~t_exit, (df.close < orl) & ~t_exit
        first = _first_per_day(brk_up | brk_dn, si.day)
        return Signals(entry=first & brk_up, exit=t_exit, short_entry=first & brk_dn, short_exit=t_exit,
                       long_stop=orl, short_stop=orh, overlays={"OR high": orh, "OR low": orl})


@register
class GoldenNumber(Strategy):
    name = "Golden number breakout"
    category = "Intraday"
    source = "GoldenRatio3.py"
    description = ("Intraday only. Golden number = 0.618 × (prior-day range + today's opening range). Buy above prior "
                   "close + golden number, short below prior close − golden number; first trigger of the day only. "
                   "Original exits: 0.5% stop and 2% target. Trades are also closed at the exit time.")
    native_short = True
    default_direction = "both"
    default_exits = {"stop": "percent", "stop_pct": 0.5, "target": "percent", "target_pct": 2.0}
    intraday_only = True
    params = [Param("ratio", 0.618, "Golden ratio", 0.1, 2.0, 0.001, help="Multiplier applied to (prior range + opening range)."),
              Param("or_minutes", 5, "Opening range (minutes)", 1, 240, 1, help=H_OR),
              Param("exit_time", 1545, "Time exit (HHMM ET)", 935, 1600, 5, help=H_EXIT_T)]

    def warmup(self, p):
        return 2

    def generate(self, df, ratio, or_minutes, exit_time):
        si, orh, orl = _opening_range(df, int(or_minutes))
        pdl = prior_day_levels(df)
        gn = ratio * ((pdl.high - pdl.low) + (orh - orl))
        buy_above, sell_below = pdl.close + gn, pdl.close - gn
        t_exit = si.minute >= _hhmm(exit_time)
        up, dn = (df.close > buy_above) & ~t_exit, (df.close < sell_below) & ~t_exit
        first = _first_per_day(up | dn, si.day)
        return Signals(entry=first & up, exit=t_exit, short_entry=first & dn, short_exit=t_exit,
                       overlays={"Buy above": buy_above, "Sell below": sell_below})


@register
class PriorDayFib(Strategy):
    name = "Prior-day Fibonacci levels"
    category = "Intraday"
    source = "GoldenRatio2.py"
    description = ("Uses yesterday's high and low. Buy level = Fib 0.5 + 0.618 × (Fib 0.382 − Fib 0.5); sell level = "
                   "Fib 0.5 + 0.618 × (Fib 0.618 − Fib 0.5). Buy when the close crosses above the buy level; exit (or "
                   "short) when it crosses below the sell level. Works on intraday and daily bars.")
    native_short = True
    params = [Param("golden", 0.618, "Golden ratio", 0.1, 2.0, 0.001, help="Weighting between the 0.5 level and the 0.382 / 0.618 levels.")]

    def generate(self, df, golden):
        p = prior_day_levels(df)
        rng = p.high - p.low
        f = lambda lvl: p.low + lvl * rng
        buy = f(0.5) + golden * (f(0.382) - f(0.5))
        sell = f(0.5) + golden * (f(0.618) - f(0.5))
        up = (df.close > buy) & (df.close.shift(1) <= buy)
        dn = (df.close < sell) & (df.close.shift(1) >= sell)
        return Signals(entry=up.fillna(False), exit=dn.fillna(False), short_entry=dn.fillna(False),
                       short_exit=up.fillna(False), overlays={"Buy level": buy, "Sell level": sell})


@register
class BearishCandleBreakdown(Strategy):
    name = "Big bearish candle breakdown"
    category = "Patterns"
    source = "ClosingBelowLow_15Mins_1Candle.py"
    description = ("Short-side scalp. After a large red candle, sell short with a stop order just below its low. The "
                   "trade closes at the stop, at the target, or at the close of the entry bar, as in the original. "
                   "Sizes are % of price instead of BankNifty points.")
    native_short = True
    default_direction = "short"
    params = [Param("body_pct", 0.22, "Min candle body %", 0.0, 10.0, 0.01,
                    help="The red candle's body must be at least this % of price (original: 100 points ≈ 0.22%)."),
              Param("tol_pct", 0.007, "Entry offset below low %", 0.0, 2.0, 0.001,
                    help="Sell-stop sits this % below the candle's low (original: 3 points)."),
              Param("stop_pct", 0.03, "Stop %", 0.005, 10.0, 0.005, help="Protective stop above entry (original: 10 points ≈ 0.02%)."),
              Param("target_pct", 0.13, "Target %", 0.01, 20.0, 0.01, help="Profit target below entry (original: 60 points ≈ 0.13%)."),
              Param("hold_bars", 1, "Bars held", 1, 20, 1, help="Close the trade at the close of this bar (1 = the entry bar).")]

    def exits(self, p):
        return {"stop": "percent", "stop_pct": p["stop_pct"], "target": "percent", "target_pct": p["target_pct"],
                "max_bars": int(p["hold_bars"]), "time_exit_at_close": True}

    def generate(self, df, body_pct, tol_pct, stop_pct, target_pct, hold_bars):
        red = df.open > df.close
        big = (df.open - df.close) >= df.close * body_pct / 100
        setup = red & big
        stop_px = (df.low * (1 - tol_pct / 100)).where(setup)
        none = pd.Series(False, index=df.index)
        # short_exit on every bar is only a fallback: with the strategy's exit rules on, the time exit at the
        # close of the entry bar comes first.
        return Signals(entry=none, exit=none, short_entry=setup, short_exit=pd.Series(True, index=df.index),
                       short_entry_stop=stop_px)


@register
class TwoBarBreakdown(Strategy):
    name = "Two-bar bearish breakdown (45_5)"
    category = "Patterns"
    source = "45_5.py"
    description = ("Short-side scalp. Two red candles in a row, each with a decent body, with lower close, high and low, "
                   "and a combined range big enough: sell short with a stop order just below the second candle's low. "
                   "Stop = entry + stop %; the trade closes at the close of the entry bar. Sizes are % of price.")
    native_short = True
    default_direction = "short"
    params = [Param("body_pct", 0.022, "Min candle body %", 0.0, 5.0, 0.001, help="Each red body must be at least this % of price (original: 10 points)."),
              Param("range_pct", 0.22, "Min two-bar range %", 0.0, 10.0, 0.01, help="First high − second low must be at least this % (original: 100 points)."),
              Param("tol_pct", 0.007, "Entry offset below low %", 0.0, 2.0, 0.001, help="Sell-stop sits this % below the second candle's low."),
              Param("stop_pct", 0.08, "Stop %", 0.005, 10.0, 0.005, help="Stop above entry (original: 30 points + 2×offset ≈ 0.08%)."),
              Param("hold_bars", 1, "Bars held", 1, 20, 1, help="Close at the close of this bar (1 = the entry bar).")]

    def exits(self, p):
        return {"stop": "percent", "stop_pct": p["stop_pct"], "max_bars": int(p["hold_bars"]), "time_exit_at_close": True}

    def generate(self, df, body_pct, range_pct, tol_pct, stop_pct, hold_bars):
        o, h, l, c = df.open, df.high, df.low, df.close
        body = (o - c)
        minb = c * body_pct / 100
        p_o, p_h, p_l, p_c = o.shift(1), h.shift(1), l.shift(1), c.shift(1)
        setup = ((p_o > p_c) & ((p_o - p_c) >= minb) & (o > c) & (body >= minb) & (c < p_c) & (h < p_h) & (l < p_l)
                 & ((p_h - l) >= c * range_pct / 100))
        stop_px = (l * (1 - tol_pct / 100)).where(setup)
        none = pd.Series(False, index=df.index)
        return Signals(entry=none, exit=none, short_entry=setup.fillna(False),
                       short_exit=pd.Series(True, index=df.index), short_entry_stop=stop_px)
