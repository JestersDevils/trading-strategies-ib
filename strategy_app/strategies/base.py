"""The common interface every strategy plugin implements.

A plugin turns OHLC bars into boolean signals evaluated at each bar's close.
The engine fills them at the NEXT bar's open (or, for stop-entry orders, when
price trades through the given level on the next bar), so a plugin must only
use data up to bar t when computing the value at bar t.

To add a strategy: create a module in this package that defines a subclass of
`Strategy`, decorate it with `@register`, and it appears in the app.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class Param:
    name: str
    default: Any
    label: str = ""
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: list[str] | None = None
    help: str = ""          # shown as the input's tooltip

    @property
    def kind(self) -> str:
        if self.choices:
            return "choice"
        if isinstance(self.default, bool):
            return "bool"
        if isinstance(self.default, int):
            return "int"
        return "float"


@dataclass
class Signals:
    entry: pd.Series                      # True on bar t -> buy at t+1 open
    exit: pd.Series                       # True on bar t -> sell (close long) at t+1 open
    short_entry: pd.Series | None = None  # None -> the long exit signal is used as the short entry
    short_exit: pd.Series | None = None   # None -> the long entry signal is used as the short exit
    # Stop-entry orders: when set (not NaN) on an entry bar, the order is a buy-stop (sell-stop for
    # shorts) at this price for the next bar only, instead of a market order at the next open.
    entry_stop: pd.Series | None = None
    short_entry_stop: pd.Series | None = None
    # Strategy-defined protective stops / targets: the level to use for the next bar (NaN = none).
    long_stop: pd.Series | None = None
    short_stop: pd.Series | None = None
    long_target: pd.Series | None = None
    short_target: pd.Series | None = None
    overlays: dict[str, pd.Series] = field(default_factory=dict)        # drawn on the price chart
    panels: dict[str, dict[str, pd.Series]] = field(default_factory=dict)  # extra sub-charts
    levels: dict[str, list[float]] = field(default_factory=dict)        # horizontal lines per panel


class Strategy:
    name: str = "Unnamed"
    category: str = "Other"
    source: str = ""          # original script(s) this was ported from
    description: str = ""
    params: list[Param] = []
    presets: dict[str, dict[str, Any]] = {}   # named parameter sets taken from the original scripts
    native_short: bool = False                # True if the strategy defines its own short rules
    default_direction: str = "long"           # "long" | "short" | "both"
    # The original script's own exit rules, applied when "Use the strategy's exit rules" is on.
    # Keys are engine Settings fields, e.g. {"stop": "percent", "stop_pct": 1.0, "max_bars": 3}.
    default_exits: dict[str, Any] = {}
    intraday_only: bool = False
    trainable: bool = False                   # True: the app's Train tab can make a model for any symbol
    test_params: dict[str, Any] = {}          # overrides the core tests need to get trades on made-up data

    def defaults(self) -> dict[str, Any]:
        return {p.name: p.default for p in self.params}

    def exits(self, p: dict[str, Any]) -> dict[str, Any]:
        """The original script's exit rules for these parameters (engine Settings overrides)."""
        return dict(self.default_exits)

    def warmup(self, p: dict[str, Any]) -> int:
        """Bars needed before signals are meaningful."""
        # Heuristic: 3x the longest integer lookback. Strategies with other needs override this.
        nums = [v for k, v in p.items() if isinstance(v, int) and not isinstance(v, bool) and "time" not in k]
        return int(min(max(nums, default=20), 400) * 3) + 5

    def notes(self, df, p, symbol="", feed="", demo=False, direction="both") -> list[str]:
        """Warnings to show above the backtest for this data and these inputs."""
        return []

    def resolve(self, p: dict[str, Any], symbol: str = "", live: bool = False) -> dict[str, Any]:
        """Final parameters for this symbol (e.g. which trained model to use)."""
        return p

    def status(self, p: dict[str, Any], symbol: str = "") -> str:
        """One line shown under the inputs."""
        return ""

    def version(self, p: dict[str, Any]) -> str:
        """Changes when files the signals depend on change, so cached results are dropped."""
        return ""

    def live_start(self, p: dict[str, Any]):
        """Fixed first date (Timestamp) of live history, or None to use the last N bars."""
        return None

    def live_block(self, p: dict[str, Any], symbol: str = "") -> str:
        """Reason live trading can't start, or an empty string."""
        return ""

    def live_notes(self) -> list[str]:
        """Extra warnings for the live tab."""
        return []

    def generate(self, df: pd.DataFrame, **p) -> Signals:
        raise NotImplementedError

    def run(self, df: pd.DataFrame, **overrides) -> Signals:
        p = {**self.defaults(), **overrides}
        sig = self.generate(df, **p)

        def _bool(s):
            return None if s is None else s.reindex(df.index).fillna(False).astype(bool)

        def _num(s):
            return None if s is None else pd.to_numeric(s.reindex(df.index), errors="coerce")

        sig.entry, sig.exit = _bool(sig.entry), _bool(sig.exit)
        sig.short_entry, sig.short_exit = _bool(sig.short_entry), _bool(sig.short_exit)
        for attr in ("entry_stop", "short_entry_stop", "long_stop", "short_stop", "long_target", "short_target"):
            setattr(sig, attr, _num(getattr(sig, attr)))
        return sig


REGISTRY: dict[str, Strategy] = {}


def register(cls):
    REGISTRY[cls.name] = cls()
    return cls
