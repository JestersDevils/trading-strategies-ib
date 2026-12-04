"""Geometric Brownian motion (GBM): the random-walk model behind Black-Scholes option pricing."""
import math

import numpy as np
import pandas as pd

from strategies.base import Param, Signals, Strategy, register

BREAKOUT, REVERSION, DRIFT = "Cone breakout", "Cone reversion", "Drift probability"


def normal_cdf(z: pd.Series) -> pd.Series:
    return z.map(lambda v: 0.5 * math.erfc(-v / math.sqrt(2)) if v == v else np.nan)


@register
class BrownianMotion(Strategy):
    name = "Brownian motion"
    category = "Statistical"
    source = "New, not in the original scripts"
    description = (
        "Treats price as a random walk with a drift (geometric Brownian motion). It measures the recent drift and "
        "volatility, then works out the range price should stay in a set number of bars later: the cone. 'Cone breakout' "
        "trades with a move that is too big to be random. 'Cone reversion' bets that such a move snaps back. 'Drift "
        "probability' trades when the model says a rise (or fall) is likely enough. Stops are set from volatility too.")
    native_short = True
    default_direction = "long"
    params = [
        Param("mode", BREAKOUT, "Trading mode", choices=[BREAKOUT, REVERSION, DRIFT],
              help="Breakout: buy above the cone, sell below its middle. Reversion: buy below the cone, sell at its "
                   "middle. Drift probability: buy when the chance of a rise is high, sell when it falls to 50%."),
        Param("lookback", 100, "Measuring window (bars)", 20, 1000, 5,
              help="Bars used to measure drift and volatility. Longer is steadier but slower to react."),
        Param("horizon", 20, "Forecast length (bars)", 1, 250, 1,
              help="How many bars ahead the model looks. The cone compares today's price with the forecast made this "
                   "many bars ago."),
        Param("cone_width", 1.5, "Cone width (std devs)", 0.25, 5.0, 0.25,
              help="Cone modes only. In a true random walk, price is inside 1.5 about 87% of the time and inside 2 about "
                   "95%. Wider means fewer trades."),
        Param("min_prob", 0.65, "Smallest probability", 0.51, 0.99, 0.01,
              help="Drift mode only. Trade when the chance of price being higher (or lower, for shorts) at the end of "
                   "the forecast is at least this."),
        Param("use_drift", True, "Include drift",
              help="Cone modes only. On: the cone follows the recent trend. Off: the cone assumes no trend."),
        Param("stop_width", 1.5, "Trailing stop (std devs)", 0.25, 10.0, 0.25,
              help="Stop distance in standard deviations of a move over the forecast length. The stop only tightens."),
        Param("max_hold", 0, "Longest hold (bars, 0 = off)", 0, 1000, 1,
              help="Get out after this many bars, at the next open."),
    ]
    presets = {
        "Breakout": {"mode": BREAKOUT, "cone_width": 1.5, "stop_width": 1.5, "max_hold": 0},
        "Reversion": {"mode": REVERSION, "cone_width": 1.5, "stop_width": 2.0, "max_hold": 20},
        "Drift probability": {"mode": DRIFT, "min_prob": 0.65, "stop_width": 2.0, "max_hold": 0},
    }

    def exits(self, p):
        return {"stop": "strategy", "max_bars": int(p["max_hold"])}

    def warmup(self, p):
        return int(p["lookback"] + p["horizon"]) + 1

    def generate(self, df, mode, lookback, horizon, cone_width, min_prob, use_drift, stop_width, max_hold):
        close = df["close"]
        ret = np.log(close).diff()
        drift, vol = ret.rolling(lookback).mean(), ret.rolling(lookback).std()      # per bar
        spread = (vol * math.sqrt(horizon)).where(vol > 1e-9)                       # typical move over the horizon

        # The forecast made `horizon` bars ago for the current bar (uses nothing newer than that bar)
        start, move, width = close.shift(horizon), drift.shift(horizon) * horizon, spread.shift(horizon) * cone_width
        mid = start * np.exp(move if use_drift else move * 0)
        upper, lower = mid * np.exp(width), mid * np.exp(-width)
        prob_up = normal_cdf(drift * horizon / spread)

        if mode == BREAKOUT:
            long_on, long_off, short_on, short_off = close > upper, close < mid, close < lower, close > mid
        elif mode == REVERSION:
            long_on, long_off, short_on, short_off = close < lower, close >= mid, close > upper, close <= mid
        else:
            long_on, long_off = prob_up >= min_prob, prob_up <= 0.5
            short_on, short_off = prob_up <= 1 - min_prob, prob_up >= 0.5
        # enter only when the condition first becomes true, so a stopped-out trade is not reopened on the next bar
        fresh = lambda s: s & ~s.shift(1, fill_value=False)
        lines = {} if mode == DRIFT else {"Cone top": upper, "Cone middle": mid, "Cone bottom": lower}
        return Signals(
            entry=fresh(long_on), exit=long_off, short_entry=fresh(short_on), short_exit=short_off,
            long_stop=close * np.exp(-stop_width * spread), short_stop=close * np.exp(stop_width * spread),
            overlays=lines, panels={"Chance of a rise": {"Probability": prob_up}},
            levels={"Chance of a rise": [0.5] + ([min_prob, 1 - min_prob] if mode == DRIFT else [])})
