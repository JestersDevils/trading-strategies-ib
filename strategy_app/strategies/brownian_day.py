"""Intraday long/short strategy around a Brownian-motion cone that starts at each day's open."""
import numpy as np
import pandas as pd

from strategies.base import Param, Signals, Strategy, register

BREAKOUT, REVERSION = "Breakout (follow the move)", "Reversion (fade the move)"
OPEN_MIN, CLOSE_MIN = 570, 960


@register
class BrownianDayTrader(Strategy):
    name = "Brownian day trader (long & short)"
    category = "Statistical"
    source = "New, not in the original scripts"
    description = (
        "Day trades both ways. Each day a Brownian-motion cone opens from the opening price: the range price should stay in "
        "if it moves randomly, using how jumpy each time of day has been lately. Breakout follows moves that leave the cone; "
        "reversion fades them back to VWAP. VWAP, trend (EMA) and relative volume must agree. It stops for the day after a "
        "small profit or a loss, and is flat by the close. The goal is to end each day positive. It is not a promise.")
    native_short = True
    default_direction = "both"
    default_exits = {"eod_flat": True}
    intraday_only = True
    params = [
        Param("mode", BREAKOUT, "Trading mode", choices=[BREAKOUT, REVERSION],
              help="Breakout buys above the cone and shorts below it. Reversion does the opposite and aims for VWAP."),
        Param("cone_width", 1.0, "Cone width (std devs)", 0.25, 4.0, 0.25,
              help="Wider means fewer, more unusual moves are traded."),
        Param("vol_days", 14, "Volatility window (days)", 5, 100, 1,
              help="Past days used to measure how much price normally moves at each time of day. Today is not included."),
        Param("use_vwap", True, "VWAP must agree",
              help="Breakout mode: only buy above today's volume-weighted average price, and only short below it."),
        Param("trend_days", 0, "Trend filter (days, 0 = off)", 0, 60, 1,
              help="Only buy above, and only short below, an EMA this many days long."),
        Param("min_rvol", 0.0, "Smallest relative volume (0 = off)", 0.0, 5.0, 0.1,
              help="Today's volume so far divided by the usual volume by this time of day. 1.2 means 20% busier."),
        Param("daily_target", 0.1, "Lock in the day at % (0 = off)", 0.0, 20.0, 0.05,
              help="The goal is a positive day. Once the day's trades are up this much after costs at a bar's close, take "
                   "the profit and stop until tomorrow. Smaller means more winning days but smaller wins."),
        Param("protect_at", 0.0, "Protect gains from % (0 = off)", 0.0, 20.0, 0.05,
              help="Once the day has been up this much after costs, get out and stop if half of the best gain is lost, "
                   "so a winning day is less likely to turn into a losing one."),
        Param("cost", 0.02, "Cost per round trip %", 0.0, 1.0, 0.01,
              help="Trading cost used when judging whether the day is positive. 0.02 matches the app's default slippage "
                   "of 1 basis point per side."),
        Param("daily_loss", 2.0, "Daily loss limit % (0 = off)", 0.0, 20.0, 0.25,
              help="Once the day's trades are down this much at a bar's close, get out and stop until tomorrow. A fast "
                   "move can lose more."),
        Param("max_trades", 3, "Most trades per day", 1, 20, 1, help="No new trade after this many in one day."),
        Param("first_minute", 30, "Wait after the open (minutes)", 0, 300, 5,
              help="No new trades until this long after 9:30."),
        Param("last_minute", 330, "Last entry (minutes after open)", 30, 385, 5,
              help="No new trades later than this. 330 is 15:00."),
    ]
    presets = {
        "Positive days (default)": {"mode": BREAKOUT, "cone_width": 1.0, "daily_target": 0.1,
                                          "trend_days": 0, "min_rvol": 0.0, "protect_at": 0.0, "daily_loss": 2.0, "max_trades": 3},
        "Most winning days, few trades": {"mode": REVERSION, "cone_width": 2.0, "daily_target": 0.1,
                                          "trend_days": 0, "min_rvol": 0.0, "protect_at": 0.0, "daily_loss": 2.0, "max_trades": 3},
        "Bigger wins, fewer winning days": {"mode": BREAKOUT, "cone_width": 1.0, "daily_target": 1.0, "trend_days": 0, "min_rvol": 0.0, "protect_at": 0.0, "daily_loss": 2.0, "max_trades": 3}}

    def warmup(self, p):
        return 1                                 # the cone is blank until enough past days exist

    def notes(self, df, p, symbol="", feed="", demo=False, direction="both"):
        return ["The goal is a positive day, but many days lose. On 2025-2026 data it was not tuned on, the default settings "
                "won 60% of the days they traded, yet lost money on 5 of 6 symbols because the losing days were bigger. "
                "Don't trade it with real money."]

    def live_notes(self):
        return ["Use 'Regular hours only'. On half days the close comes early and the position would be held until the next "
                "open, so stop it on those days. The exits work only while this page is open."]

    def generate(self, df, mode, cone_width, vol_days, use_vwap, trend_days, min_rvol, daily_target, protect_at, cost,
                 daily_loss, max_trades, first_minute, last_minute):
        t = df.index.tz_localize(None) if df.index.tz is not None else df.index
        minute = np.asarray(t.hour * 60 + t.minute)
        n, nan = len(df), np.full(len(df), np.nan)
        out = {k: np.zeros(n, bool) for k in ("le", "lx", "se", "sx")}

        def s(x):
            return pd.Series(x, index=df.index)
        step = pd.Series(t).diff().min().total_seconds() / 60 if n > 2 else 1e9
        if step > 60:
            return Signals(s(out["le"]), s(out["lx"]), s(out["se"]), s(out["sx"]))
        rth = (minute >= OPEN_MIN) & (minute < CLOSE_MIN)
        d = df[rth].copy()
        day, slot = t[rth].normalize(), minute[rth]
        g = d.groupby(day)
        day_open = g["open"].transform("first")
        prev = d["close"].shift(1)
        new_day = np.r_[True, day[1:] != day[:-1]] if len(d) else np.zeros(0, bool)
        ret = np.log(d["close"] / d["open"].where(new_day, prev))
        prev_close = prev.where(new_day).groupby(day).transform("first")

        # Brownian motion on a clock that ticks faster when the market is busier: the variance of each time of day
        def usual(x):                            # mean of the same time of day over earlier days only
            return s(0).iloc[:0] if not len(d) else x.groupby(slot).transform(
                lambda v: v.shift(1).rolling(vol_days, min_periods=max(3, vol_days // 2)).mean())
        var = usual(ret ** 2)
        width = cone_width * np.sqrt(var.groupby(day).cumsum().where(var.notna()))
        top_from = np.fmax(day_open, prev_close.fillna(day_open))
        low_from = np.fmin(day_open, prev_close.fillna(day_open))
        upper, lower = top_from * np.exp(width), low_from * np.exp(-width)
        typical = (d["high"] + d["low"] + d["close"]) / 3
        cv = d["volume"].groupby(day).cumsum()
        vwap = ((typical * d["volume"]).groupby(day).cumsum() / cv.where(cv > 0)).fillna(d["close"])
        rvol = cv / usual(cv)
        ema = d["close"].ewm(span=max(2, trend_days * 390 / step), adjust=False).mean()

        C, O, U, D, V = (x.to_numpy(float) for x in (d["close"], d["open"], upper, lower, vwap))
        R, E = rvol.to_numpy(float), ema.to_numpy(float)
        pos_ix = np.flatnonzero(rth)
        follow = mode == BREAKOUT
        pos, entry, done, trades, closed, best = 0, np.nan, False, 0, 0.0, 0.0
        for i in range(len(d)):
            k = pos_ix[i]
            if new_day[i]:
                done, trades, closed, best = False, 0, 0.0, 0.0
                if pos and i and np.isnan(entry):
                    entry = O[i]
                carried = pos != 0
            else:
                carried = False
            if pos and np.isnan(entry):
                entry = O[i]                     # the order from the last close filled at this open
            since = slot[i] - OPEN_MIN + step    # minutes since the open at this bar's close
            ending = slot[i] + 2 * step >= CLOSE_MIN
            if pos:
                total = closed + pos * (C[i] / entry - 1) * 100 - cost
                best = max(best, total)
                kept = protect_at and best >= protect_at and total <= best / 2
                hit = kept or (daily_target and total >= daily_target) or (daily_loss and total <= -daily_loss)
                if follow:                       # trail at VWAP or the cone edge, whichever is tighter
                    back = C[i] < max(U[i], V[i]) if pos > 0 else C[i] > min(D[i], V[i])
                else:
                    back = C[i] >= V[i] if pos > 0 else C[i] <= V[i]
                if hit or back or ending or carried:
                    out["lx" if pos > 0 else "sx"][k] = True
                    closed, pos, entry = total, 0, np.nan
                    done = done or bool(hit)
                continue
            if done or ending or trades >= max_trades or since < first_minute or since > last_minute or np.isnan(U[i]):
                continue
            side = (1 if C[i] > U[i] else -1 if C[i] < D[i] else 0) * (1 if follow else -1)
            if side and follow and use_vwap and side * (C[i] - V[i]) <= 0:
                side = 0
            if side and trend_days and side * (C[i] - E[i]) <= 0:
                side = 0
            if side and min_rvol and not R[i] >= min_rvol:
                side = 0
            if side:
                out["le" if side > 0 else "se"][k] = True
                pos, entry, trades = side, np.nan, trades + 1
        lines = {}
        for label, x in (("Cone top", U), ("Cone bottom", D), ("VWAP", V)):
            y = nan.copy()
            y[pos_ix] = x
            lines[label] = s(y)
        return Signals(entry=s(out["le"]), exit=s(out["lx"]), short_entry=s(out["se"]), short_exit=s(out["sx"]),
                       overlays=lines)
