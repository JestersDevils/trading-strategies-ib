"""Combine two strategies: trade only when both give the same signal. Works with any two in the registry.

A `Combined` behaves like a single strategy, so backtest, replay and live paper all use it unchanged.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from engine import Settings, backtest
from strategies.base import Signals, Strategy

SIGNALS, POSITIONS = "Same signal close together", "Both in the same position"
EXIT_EITHER, EXIT_BOTH = "When either one exits", "When both have exited"
EXIT_FIRST, EXIT_SECOND = "When the first one exits", "When the second one exits"
MODES = [SIGNALS, POSITIONS]
EXITS = [EXIT_EITHER, EXIT_BOTH, EXIT_FIRST, EXIT_SECOND]
STOPS_FROM = ["First strategy", "Second strategy", "Neither"]
LEVELS = ("long_stop", "short_stop", "long_target", "short_target")


def normalise(sig: Signals, df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Plain entry/exit arrays. An opposite entry also counts as an exit.

    A stop-entry order only counts as an entry on the bar where price actually reaches its level."""
    arr = {k: None if getattr(sig, k) is None else getattr(sig, k).to_numpy(bool)
           for k in ("entry", "exit", "short_entry", "short_exit")}
    le, lx = arr["entry"], arr["exit"]
    se = lx if arr["short_entry"] is None else arr["short_entry"]        # same fallbacks as the engine
    sx = le if arr["short_exit"] is None else arr["short_exit"]

    def triggered(on, level, hit):
        if level is None:
            return on
        lv = level.to_numpy(float)
        waiting = on & ~np.isnan(lv)
        out = on & ~waiting
        out[1:] |= waiting[:-1] & hit(lv[:-1])
        return out
    hi, lo = df["high"].to_numpy(), df["low"].to_numpy()
    le2 = triggered(le, sig.entry_stop, lambda v: hi[1:] >= v)
    se2 = triggered(se, sig.short_entry_stop, lambda v: lo[1:] <= v)
    return {"le": le2, "lx": lx | se2, "se": se2, "sx": sx | le2}


def active(on: np.ndarray, off: np.ndarray, window: int) -> np.ndarray:
    """True while the last `on` is at most `window` bars old and no `off` has come after it."""
    i = np.arange(len(on))
    last_on = np.maximum.accumulate(np.where(on, i, -10**9))
    last_off = np.maximum.accumulate(np.where(off, i, -10**9 - 1))
    return (i - last_on <= window) & (last_on >= last_off)


def fresh(x: np.ndarray) -> np.ndarray:
    return x & ~np.r_[False, x[:-1]]


class Combined(Strategy):
    category = "Combined"

    def __init__(self, a: Strategy, b: Strategy):
        self.a, self.b = a, b
        self.name = f"{a.name} + {b.name}"
        self.source = f"{a.source}; {b.source}"
        self.description = f"Trades only when {a.name} and {b.name} agree."
        self.native_short = a.native_short or b.native_short
        self.default_direction = a.default_direction if a.default_direction == b.default_direction else "both"
        self.intraday_only = a.intraday_only or b.intraday_only
        self.trainable = a.trainable or b.trainable

    # p = {"a": first strategy's inputs, "b": second's, "mode", "window", "exit_when", "stops_from"}
    def pairs(self, p):
        return (self.a, p["a"]), (self.b, p["b"])

    def resolve(self, p, symbol="", live=False):
        return {**p, "a": self.a.resolve(p["a"], symbol, live), "b": self.b.resolve(p["b"], symbol, live)}

    def status(self, p, symbol=""):
        return " ".join(t for t in (s.status(q, symbol) for s, q in self.pairs(p)) if t)

    def version(self, p):
        return "|".join(s.version(q) for s, q in self.pairs(p))

    def live_start(self, p):
        return min((t for t in (s.live_start(q) for s, q in self.pairs(p)) if t is not None), default=None)

    def live_block(self, p, symbol=""):
        return " ".join(t for t in (s.live_block(q, symbol) for s, q in self.pairs(p)) if t)

    def live_notes(self):
        return list(dict.fromkeys(self.a.live_notes() + self.b.live_notes()))

    def notes(self, df, p, symbol="", feed="", demo=False, direction="both"):
        return [f"{s.name}: {n}" for s, q in self.pairs(p) for n in s.notes(df, q, symbol, feed, demo, direction)]

    def warmup(self, p):
        return max(s.warmup(q) for s, q in self.pairs(p))

    def _risk(self, p):
        return {"First strategy": (self.a, p["a"]), "Second strategy": (self.b, p["b"])}.get(p["stops_from"])

    def exits(self, p):
        src = self._risk(p)
        return src[0].exits(src[1]) if src else {}

    def run(self, df, **p):
        sa, sb = self.a.run(df, **p["a"]), self.b.run(df, **p["b"])
        na, nb = normalise(sa, df), normalise(sb, df)
        if p["mode"] == POSITIONS:
            la, sha = self._positions(df, self.a, p["a"], sa, na)
            lb, shb = self._positions(df, self.b, p["b"], sb, nb)
            longs, shorts = fresh(la & lb), fresh(sha & shb)
            out_l, out_s = (~la, ~lb), (~sha, ~shb)
        else:
            w = int(p["window"])
            longs = fresh(active(na["le"], na["lx"], w) & active(nb["le"], nb["lx"], w))
            shorts = fresh(active(na["se"], na["sx"], w) & active(nb["se"], nb["sx"], w))
            # "both exited" allows the two exits to be as far apart as the two entries
            out_l, out_s = (na["lx"], nb["lx"]), (na["sx"], nb["sx"])
            if p["exit_when"] == EXIT_BOTH:
                out_l = tuple(active(n["lx"], n["le"], w) for n in (na, nb))
                out_s = tuple(active(n["sx"], n["se"], w) for n in (na, nb))

        def leave(t):
            return {EXIT_EITHER: t[0] | t[1], EXIT_BOTH: t[0] & t[1], EXIT_FIRST: t[0], EXIT_SECOND: t[1]}[p["exit_when"]]

        def series(x):
            return pd.Series(x, index=df.index)
        src = {"First strategy": sa, "Second strategy": sb}.get(p["stops_from"])
        sig = Signals(entry=series(longs), exit=series(leave(out_l) & ~longs),
                      short_entry=series(shorts), short_exit=series(leave(out_s) & ~shorts),
                      **({k: getattr(src, k) for k in LEVELS} if src else {}))
        for label, s in ((self.a.name, sa), (self.b.name, sb)):
            sig.overlays.update({f"{label}: {k}": v for k, v in s.overlays.items()})
            for k, d in s.panels.items():
                key = k if k not in sig.panels else f"{k} ({label})"
                sig.panels[key] = d
                if k in s.levels:
                    sig.levels[key] = s.levels[k]
        return sig

    @staticmethod
    def _positions(df, strat, p, sig, n):
        """(wants long, wants short) at each bar's close, from the strategy's own backtest with its own stops."""
        full = replace(sig, exit=pd.Series(sig.exit.to_numpy(bool) | n["se"], index=df.index),
                       short_entry=pd.Series(sig.exit.to_numpy(bool), index=df.index) if sig.short_entry is None else sig.short_entry,
                       short_exit=pd.Series(n["sx"], index=df.index))
        out = []
        for side, sign in (("long", 1), ("short", -1)):
            s = Settings(direction=side, fractional=True, warmup=strat.warmup(p),
                         **{**strat.exits(p), "sizing": "percent_equity", "percent_equity": 10.0})
            out.append(backtest(df, full, s).wanted.to_numpy() == sign)
        return out
