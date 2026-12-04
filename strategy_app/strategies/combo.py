"""Combined strategies built from several of the ported building blocks."""
import pandas as pd

from indicators import crossed_above, crossed_below, rsi, sma
from strategies.base import Param, Signals, Strategy, register


@register
class BollingerRSIGoldenCross(Strategy):
    name = "Bollinger + RSI + Golden Cross"
    category = "Combined"
    source = "New: combines Bollinger Band breakout, RSI overbought/oversold (RSI_Analysis.py) and Golden Cross (GoldenCrossStrategy.py)"
    description = (
        "Golden Cross sets the trend (fast SMA above slow SMA = uptrend, below = downtrend). "
        "Trend breakout mode: in an uptrend, buy when the close breaks above the upper Bollinger Band with RSI above "
        "the momentum floor but not yet overbought. Sell when RSI falls back below the overbought level after "
        "reaching it, when the close drops below the middle band, or on a death cross. "
        "Pullback mode: in an uptrend, buy when the close is below the lower band and RSI is oversold. Sell when the "
        "close gets back to the middle band, RSI turns overbought, or on a death cross. "
        "Shorts mirror both modes in a downtrend.")
    native_short = True
    params = [
        Param("mode", "trend breakout", "Combination mode", choices=["trend breakout", "pullback in trend"],
              help="trend breakout: buy strength breaking out of the bands. pullback in trend: buy oversold dips "
                   "below the lower band while the long-term trend is up."),
        Param("bb_len", 20, "Bollinger length", 5, 200, 1, help="Bars in the Bollinger Band moving average."),
        Param("bb_mult", 2.0, "Bollinger width (std devs)", 0.5, 5.0, 0.1,
              help="Band distance from the middle line, in standard deviations. Wider = fewer, stronger breakouts."),
        Param("rsi_len", 14, "RSI length", 2, 50, 1, help="RSI lookback (Wilder)."),
        Param("overbought", 70.0, "RSI overbought", 50.0, 95.0, 1.0,
              help="Breakout mode: no new buys above this, and a fall back below it after reaching it is an exit. "
                   "Pullback mode: exit when RSI reaches it."),
        Param("oversold", 30.0, "RSI oversold", 5.0, 50.0, 1.0,
              help="Pullback mode: buy only when RSI is below this. Mirrors the overbought level for shorts in "
                   "breakout mode."),
        Param("rsi_floor", 50.0, "Breakout RSI floor", 0.0, 90.0, 1.0,
              help="Breakout mode: RSI must be above this for a buy (momentum confirmation). 0 disables."),
        Param("fast", 50, "Golden Cross fast SMA", 5, 200, 1, help="Fast moving average of the trend filter."),
        Param("slow", 200, "Golden Cross slow SMA", 10, 400, 1, help="Slow moving average of the trend filter."),
        Param("use_trend", True, "Require Golden Cross trend",
              help="On: only buy in an uptrend and short in a downtrend, and exit on a cross against the position. "
                   "Off: ignore the moving averages."),
        Param("use_rsi", True, "Use RSI conditions", help="Off: drop all RSI conditions, keeping the bands and trend only."),
    ]
    presets = {
        "Trend breakout (20/2, RSI 14 70/30, SMA 50/200)": {"mode": "trend breakout", "fast": 50, "slow": 200},
        "Pullback in trend (20/2, RSI 14 70/30, SMA 50/200)": {"mode": "pullback in trend", "fast": 50, "slow": 200},
        "Faster swing (20/2, RSI 14, SMA 20/50)": {"mode": "trend breakout", "fast": 20, "slow": 50},
    }

    def exits(self, p):
        # Buying dips needs a protective stop: a dip below the lower band can keep falling.
        return {"stop": "atr", "stop_atr_mult": 2.0, "stop_atr_len": 14} if p["mode"] == "pullback in trend" else {}

    def warmup(self, p):
        return max(int(p["slow"]), int(p["bb_len"]), int(p["rsi_len"]) * 3) + 5

    def generate(self, df, mode, bb_len, bb_mult, rsi_len, overbought, oversold, rsi_floor, fast, slow,
                 use_trend, use_rsi):
        c = df.close
        mid = sma(c, bb_len)
        dev = c.rolling(bb_len, min_periods=bb_len).std()
        upper, lower = mid + bb_mult * dev, mid - bb_mult * dev
        r = rsi(c, rsi_len)
        f, s = sma(c, fast), sma(c, slow)
        always = pd.Series(True, index=df.index)
        never = pd.Series(False, index=df.index)
        up_trend = (f > s).fillna(False) if use_trend else always
        dn_trend = (f < s).fillna(False) if use_trend else always
        death, golden = (crossed_below(f, s), crossed_above(f, s)) if use_trend else (never, never)

        if mode == "trend breakout":
            le = crossed_above(c, upper) & up_trend
            se = crossed_below(c, lower) & dn_trend
            lx = crossed_below(c, mid) | death
            sx = crossed_above(c, mid) | golden
            if use_rsi:
                le &= (r < overbought) & ((r > rsi_floor) if rsi_floor > 0 else always)
                se &= (r > oversold) & ((r < 100 - rsi_floor) if rsi_floor > 0 else always)
                lx |= crossed_below(r, overbought)          # momentum peaked and is fading
                sx |= crossed_above(r, oversold)
        else:
            le = (c < lower) & up_trend
            se = (c > upper) & dn_trend
            lx = crossed_above(c, mid) | death
            sx = crossed_below(c, mid) | golden
            if use_rsi:
                le &= r < oversold
                se &= r > overbought
                lx |= r > overbought
                sx |= r < oversold

        return Signals(entry=le.fillna(False), exit=lx.fillna(False), short_entry=se.fillna(False),
                       short_exit=sx.fillna(False),
                       overlays={"BB upper": upper, "BB middle": mid, "BB lower": lower,
                                 f"SMA {fast}": f, f"SMA {slow}": s},
                       panels={"RSI": {"RSI": r}}, levels={"RSI": [oversold, rsi_floor, overbought] if rsi_floor else
                                                            [oversold, overbought]})
