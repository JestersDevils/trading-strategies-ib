"""Moving-average and trend-filter strategies."""
import numpy as np
import pandas as pd

from indicators import (HTF_CHOICES, atr, crossed_above, crossed_below, dmi, ema, htf_apply, hull, kalman_trend, sma,
                        sma_atr, vema, vidya)
from strategies.base import Param, Signals, Strategy, register


@register
class ThreeEMA(Strategy):
    name = "3-EMA crossover"
    category = "Moving averages"
    source = "3-EMA-Crossover.py"
    description = ("Long while fast > medium > slow EMA, exit when that order breaks. In long/short mode it shorts "
                   "fast < medium < slow, as the original did.")
    native_short = True
    params = [Param("fast", 9, "Fast EMA", 2, 100, 1, help="Shortest EMA: reacts first."),
              Param("medium", 21, "Medium EMA", 3, 200, 1, help="Middle EMA."),
              Param("slow", 50, "Slow EMA", 5, 400, 1, help="Longest EMA: the overall trend.")]

    def generate(self, df, fast, medium, slow):
        f, m, s = ema(df.close, fast), ema(df.close, medium), ema(df.close, slow)
        bull = ((f > m) & (m > s)).fillna(False)
        bear = ((f < m) & (m < s)).fillna(False)
        return Signals(entry=bull & ~bull.shift(1, fill_value=False), exit=~bull & bull.shift(1, fill_value=False),
                       short_entry=bear & ~bear.shift(1, fill_value=False), short_exit=~bear & bear.shift(1, fill_value=False),
                       overlays={f"EMA {fast}": f, f"EMA {medium}": m, f"EMA {slow}": s})


@register
class GoldenCross(Strategy):
    name = "Golden Cross"
    category = "Moving averages"
    source = "GoldenCrossStrategy.py, Double Golden Cross strategy.py, ma_cross_optimizer.py"
    description = "Buy when the fast SMA crosses above the slow SMA; sell on the death cross."
    params = [Param("fast", 50, "Fast SMA", 2, 200, 1, help="Short moving average (classic: 50 days)."),
              Param("slow", 200, "Slow SMA", 3, 400, 1, help="Long moving average (classic: 200 days).")]
    presets = {"Golden Cross 50 / 200": {"fast": 50, "slow": 200},
               "Double Golden Cross 8 / 21": {"fast": 8, "slow": 21}}

    def generate(self, df, fast, slow):
        f, s = sma(df.close, fast), sma(df.close, slow)
        return Signals(entry=crossed_above(f, s), exit=crossed_below(f, s),
                       overlays={f"SMA {fast}": f, f"SMA {slow}": s})


@register
class MACD(Strategy):
    name = "MACD crossover"
    category = "Moving averages"
    source = "MACD_KNN.py (MACD part; the KNN filter is in 'ML classifier')"
    description = "Buy when MACD crosses above its signal line, sell when it crosses below."
    native_short = True
    params = [Param("fast", 12, "Fast EMA", 2, 50, 1, help="Fast EMA of MACD."),
              Param("slow", 26, "Slow EMA", 5, 100, 1, help="Slow EMA of MACD."),
              Param("signal", 9, "Signal SMA", 2, 50, 1, help="Smoothing of MACD (an SMA, as in the original)."),
              Param("above_zero", False, "Only enter above zero line",
                    help="Only buy when MACD itself is above zero (and only short below zero).")]

    def generate(self, df, fast, slow, signal, above_zero):
        macd = ema(df.close, fast) - ema(df.close, slow)
        sig = macd.rolling(signal, min_periods=signal).mean()
        up, dn = crossed_above(macd, sig), crossed_below(macd, sig)
        le, se = (up & (macd > 0), dn & (macd < 0)) if above_zero else (up, dn)
        return Signals(entry=le, exit=dn, short_entry=se, short_exit=up,
                       panels={"MACD": {"MACD": macd, "Signal": sig, "Histogram": macd - sig}}, levels={"MACD": [0.0]})


@register
class HullSuite(Strategy):
    name = "Hull Suite"
    category = "Moving averages"
    source = "Regime_Adaptive_Hull_Suite_Strategy.py, Hull_Suite_Rolling_Walk_Forward.py (single parameter set)"
    description = "Buy when the Hull line crosses above its value 2 bars ago (MHULL/SHULL); sell on the reverse cross."
    native_short = True
    params = [Param("variation", "Hma", "Variation", choices=["Hma", "Ehma", "Thma"],
                    help="Hma = Hull MA (WMAs), Ehma = exponential Hull, Thma = triple Hull (smoothest)."),
              Param("length", 55, "Length", 5, 300, 1, help="Hull length. 55 is the Hull Suite default.")]

    def warmup(self, p):
        return int(p["length"]) * 2 + 5

    def generate(self, df, variation, length):
        mhull = hull(df.close, variation, int(length))
        shull = mhull.shift(2)
        up = ((mhull > shull) & (mhull.shift(1) < shull.shift(1))).fillna(False)
        dn = ((mhull < shull) & (mhull.shift(1) > shull.shift(1))).fillna(False)
        return Signals(entry=up, exit=dn, overlays={"MHULL": mhull, "SHULL": shull})


@register
class VIDYA(Strategy):
    name = "VIDYA bands"
    category = "Moving averages"
    source = "VIDYA_Trading_Strategy.py"
    description = ("Buy when the close crosses above VIDYA + k·ATR, sell when it crosses below VIDYA − k·ATR "
                   "(short there in long/short mode). Optional range/body volatility filter on entries.")
    native_short = True
    params = [Param("length", 10, "VIDYA length", 2, 100, 1,
                    help="Base length of the Variable Index Dynamic Average: it speeds up when momentum (CMO) is strong."),
              Param("momentum", 20, "CMO period", 2, 100, 1, help="Lookback of the Chande Momentum Oscillator that drives VIDYA's speed."),
              Param("band", 2.0, "Band distance (ATR)", 0.1, 10.0, 0.1, help="Distance of the bands from VIDYA, in ATRs."),
              Param("atr_period", 200, "ATR period", 5, 400, 1, help="ATR lookback for the band width."),
              Param("vol_filter", True, "Volatility filter on entries",
                    help="Only take signals on bars whose range is > 0.5× and body > 0.3× their 20-bar averages.")]

    def warmup(self, p):
        return int(p["atr_period"]) + 20

    def generate(self, df, length, momentum, band, atr_period, vol_filter):
        v = vidya(df.close, int(length), int(momentum))
        a = atr(df, int(atr_period))
        upper, lower = v + band * a, v - band * a
        le, se = crossed_above(df.close, upper), crossed_below(df.close, lower)
        if vol_filter:
            rng, body = df.high - df.low, (df.close - df.open).abs()
            ok = ((rng > rng.rolling(20).mean() * 0.5) & (body > body.rolling(20).mean() * 0.3)).fillna(False)
            le, se = le & ok, se & ok
        return Signals(entry=le, exit=crossed_below(df.close, lower), short_entry=se,
                       short_exit=crossed_above(df.close, upper),
                       overlays={"VIDYA": v, "Upper band": upper, "Lower band": lower})


@register
class DMIEMA(Strategy):
    name = "DMI + EMA trend"
    category = "Moving averages"
    source = "DMI_EMA_Strategy.py"
    description = ("Buy when +DI crosses above −DI with ADX above the threshold and EMA short above EMA long. Exit when "
                   "−DI moves back above +DI. Shorts mirror this.")
    native_short = True
    params = [Param("dmi_len", 14, "DMI length", 2, 100, 1, help="Lookback of +DI, −DI and ADX (Wilder)."),
              Param("ema_short", 12, "EMA short", 2, 200, 1, help="Fast EMA of the trend filter."),
              Param("ema_long", 50, "EMA long", 3, 400, 1, help="Slow EMA of the trend filter."),
              Param("adx_min", 20.0, "ADX threshold", 0.0, 100.0, 1.0,
                    help="ADX must be above this for an entry, i.e. the trend must have some strength.")]

    def generate(self, df, dmi_len, ema_short, ema_long, adx_min):
        d = dmi(df, dmi_len)
        es, el = ema(df.close, ema_short), ema(df.close, ema_long)
        buy = crossed_above(d.plus_di, d.minus_di) & (d.adx > adx_min) & (es > el)
        sell = crossed_above(d.minus_di, d.plus_di) & (d.adx > adx_min) & (es < el)
        return Signals(entry=buy, exit=(d.plus_di < d.minus_di) | sell, short_entry=sell,
                       short_exit=(d.minus_di < d.plus_di) | buy,
                       overlays={f"EMA {ema_short}": es, f"EMA {ema_long}": el},
                       panels={"DMI": {"+DI": d.plus_di, "−DI": d.minus_di, "ADX": d.adx}}, levels={"DMI": [adx_min]})


@register
class EMATwoTimeframe(Strategy):
    name = "EMA two-timeframe"
    category = "Moving averages"
    source = "EMA_Day_Min.py, EMA_Day_Min_BnF.py, EMA_Min_Day_Nifty_Options.py (underlying signal)"
    description = ("A higher-timeframe EMA pair sets the bias and a chart-timeframe EMA pair times the trade. Buy when "
                   "both say up; exit when the chart pair turns down. Shorts mirror this. The originals traded "
                   "intraday bars with daily EMAs.")
    native_short = True
    params = [Param("htf", "1 Day", "Higher timeframe", choices=HTF_CHOICES,
                    help="Timeframe of the bias EMAs. Uses the last completed bar of that timeframe."),
              Param("htf_fast", 5, "HTF fast EMA", 2, 100, 1, help="Fast EMA on the higher timeframe (original: 5 days)."),
              Param("htf_slow", 10, "HTF slow EMA", 3, 200, 1, help="Slow EMA on the higher timeframe (original: 10 days)."),
              Param("fast", 11, "Chart fast EMA", 2, 200, 1, help="Fast EMA on the chart timeframe (original: 11)."),
              Param("slow", 24, "Chart slow EMA", 3, 400, 1, help="Slow EMA on the chart timeframe (original: 24).")]

    def generate(self, df, htf, htf_fast, htf_slow, fast, slow):
        bias = htf_apply(df, htf, lambda h: np.sign(ema(h.close, htf_fast) - ema(h.close, htf_slow)))
        f, s = ema(df.close, fast), ema(df.close, slow)
        m = np.sign(f - s)
        both_up, both_dn = (bias > 0) & (m > 0), (bias < 0) & (m < 0)
        return Signals(entry=both_up & ~both_up.shift(1, fill_value=False), exit=m < 0,
                       short_entry=both_dn & ~both_dn.shift(1, fill_value=False), short_exit=m > 0,
                       overlays={f"EMA {fast}": f, f"EMA {slow}": s},
                       panels={"Higher-timeframe bias": {"Bias (+1 up / −1 down)": bias}})


@register
class VEMA(Strategy):
    name = "Volatility-adaptive EMA (VEMA)"
    category = "Adaptive"
    source = "vema_backtester.py, Adaptive_indicators.py"
    description = ("An EMA whose period shrinks from N base toward N min as ATR rises above its average. Buy when the "
                   "close crosses above it while it slopes up; exit on a cross below or when it turns down. Original "
                   "exits add a 2×ATR stop sized at 1% risk.")
    default_exits = {"stop": "atr", "stop_atr_mult": 2.0, "sizing": "risk_percent", "risk_percent": 1.0}
    params = [Param("n_base", 50, "N base", 5, 300, 1, help="EMA length in calm markets."),
              Param("n_min", 8, "N min", 2, 100, 1, help="Shortest EMA length, reached when volatility jumps."),
              Param("atr_len", 14, "ATR length", 2, 100, 1, help="ATR lookback for the volatility ratio."),
              Param("atr_ma_len", 50, "ATR average length", 5, 300, 1, help="Average ATR the current ATR is compared with."),
              Param("k", 1.5, "Sensitivity", 0.1, 10.0, 0.1, help="How fast the length shrinks as ATR / average ATR rises above 1.")]

    def generate(self, df, n_base, n_min, atr_len, atr_ma_len, k):
        v = vema(df, n_base, n_min, atr_len, atr_ma_len, k)
        slope = v.diff()
        above = df.close > v
        cross_up, cross_dn = above & ~above.shift(1, fill_value=False), ~above & above.shift(1, fill_value=False)
        return Signals(entry=cross_up & (slope > 1e-6), exit=cross_dn | (slope < -1e-6), overlays={"VEMA": v})


@register
class Kalman(Strategy):
    name = "Kalman trend"
    category = "Adaptive"
    source = "kalman_strategy.py, Adaptive_indicators.py"
    description = ("A constant-velocity Kalman filter tracks price level and speed. Buy when the close crosses above the "
                   "level with positive velocity; exit when the close is below it or velocity turns negative. "
                   "Original exits add a 2×ATR stop sized at 1% risk.")
    default_exits = {"stop": "atr", "stop_atr_mult": 2.0, "sizing": "risk_percent", "risk_percent": 1.0}
    params = [Param("atr_len", 14, "ATR length", 2, 100, 1, help="ATR used to adapt the filter's noise to volatility."),
              Param("atr_ma_len", 50, "ATR average length", 5, 300, 1, help="Average ATR for the volatility ratio."),
              Param("q_level", 1e-4, "Level noise (Q)", 1e-7, 1.0, 1e-5,
                    help="Process noise of the level. Higher = the line follows price faster."),
              Param("q_vel", 1e-6, "Velocity noise", 1e-9, 1.0, 1e-7,
                    help="Process noise of the velocity. Higher = speed changes are picked up faster.")]

    def generate(self, df, atr_len, atr_ma_len, q_level, q_vel):
        k = kalman_trend(df, atr_len, atr_ma_len, q_level, q_vel)
        above = df.close > k.level
        up = above & ~above.shift(1, fill_value=False)
        return Signals(entry=up & (k.velocity > 0), exit=(df.close < k.level) | (k.velocity < 0),
                       overlays={"Kalman level": k.level}, panels={"Kalman velocity": {"Velocity": k.velocity}},
                       levels={"Kalman velocity": [0.0]})


@register
class RegimeAdaptive(Strategy):
    name = "Regime-adaptive (trend / sideways)"
    category = "Adaptive"
    source = "regime_strategy.py, Adaptive_indicators.py"
    description = ("Classifies each bar by volatility (short ATR / long ATR) and momentum (EMA spread / ATR). In trend "
                   "regimes it buys a cross above a VEMA that is rising; in sideways regimes it buys dips 0.5% below the "
                   "20-bar median and exits above it. Original exits add a 2×ATR stop sized at 1% risk.")
    default_exits = {"stop": "atr", "stop_atr_mult": 2.0, "sizing": "risk_percent", "risk_percent": 1.0}
    params = [Param("v_low", 0.9, "Low-volatility below", 0.1, 3.0, 0.05, help="ATR ratio below this counts as low volatility."),
              Param("v_high", 1.2, "High-volatility above", 0.1, 5.0, 0.05, help="ATR ratio above this counts as high volatility."),
              Param("mom_mult", 0.1, "Trend if |momentum| ≥", 0.0, 5.0, 0.05,
                    help="Normalised momentum (EMA12 − EMA26) / ATR needed to call the regime a trend."),
              Param("dip_pct", 0.5, "Sideways dip %", 0.0, 10.0, 0.1,
                    help="In sideways regimes, buy when the close is this % below the 20-bar median.")]

    def generate(self, df, v_low, v_high, mom_mult, dip_pct):
        a_s, a_l = sma_atr(df, 14), sma_atr(df, 50)
        v = (a_s / a_l).fillna(1.0)
        mom = (ema(df.close, 12) - ema(df.close, 26)) / (a_s + 1e-12)
        trend = ((v < v_low) & (mom.abs() >= mom_mult)) | ((v >= v_high) & (mom.abs() >= mom_mult))
        ve = vema(df)
        med = df.close.rolling(20, min_periods=1).median()
        ind = ve.where(trend, med)
        slope = ind.diff()
        above = df.close > ind
        cu, cd = above & ~above.shift(1, fill_value=False), ~above & above.shift(1, fill_value=False)
        entry = (trend & cu & (slope > 0)) | (~trend & (df.close < ind * (1 - dip_pct / 100)))
        exit_ = (trend & cd) | (~trend & (df.close > ind))
        return Signals(entry=entry, exit=exit_, overlays={"Regime indicator": ind},
                       panels={"Regime (1 trend, 0 sideways)": {"Trend regime": trend.astype(float)}})


@register
class GoldenRatioBands(Strategy):
    name = "Golden Ratio bands"
    category = "Bands & levels"
    source = "Golden Ratio Bands strategy.py"
    description = ("Rolling high/low range over a window. Buy when the close is above the upper band "
                   "(high − 0.618 × range); go flat when it is below the lower band (low + lower ratio × range). With "
                   "the original ratios (0.618 / 0.382) both bands are the same line.")
    params = [Param("window", 26, "Window (bars)", 5, 1000, 1,
                    help="Bars in the rolling high/low (original: 26 × 15-minute bars ≈ one day)."),
              Param("upper_ratio", 0.618, "Upper ratio", 0.0, 1.0, 0.001, help="Upper band = rolling high − ratio × range."),
              Param("lower_ratio", 0.382, "Lower ratio", 0.0, 1.0, 0.001, help="Lower band = rolling low + ratio × range.")]

    def generate(self, df, window, upper_ratio, lower_ratio):
        hi, lo = df.high.rolling(window).max(), df.low.rolling(window).min()
        rng = hi - lo
        ub, lb = hi - rng * upper_ratio, lo + rng * lower_ratio
        return Signals(entry=crossed_above(df.close, ub), exit=crossed_below(df.close, lb),
                       overlays={"Upper band": ub, "Lower band": lb})


@register
class GoldenRatioLevels(Strategy):
    name = "Golden Ratio midpoint levels"
    category = "Bands & levels"
    source = "GoldenRatio1.py"
    description = ("Levels at the 30-bar high/low midpoint ± 0.382 × the 20-bar range. Long when the close is above "
                   "the upper level, short when it is below the lower level, and hold in between.")
    native_short = True
    default_direction = "both"
    params = [Param("range_len", 20, "Range window", 2, 500, 1, help="Bars for the high-low range."),
              Param("mid_len", 30, "Midpoint window", 2, 500, 1, help="Bars for the high/low midpoint."),
              Param("ratio", 0.382, "Level ratio", 0.0, 1.0, 0.001, help="Levels = midpoint ± ratio × range.")]

    def generate(self, df, range_len, mid_len, ratio):
        rng = df.high.rolling(range_len).max() - df.low.rolling(range_len).min()
        mid = (df.high.rolling(mid_len).max() + df.low.rolling(mid_len).min()) / 2
        up_l, lo_l = mid + ratio * rng, mid - ratio * rng
        above, below = df.close > up_l, df.close < lo_l
        return Signals(entry=above & ~above.shift(1, fill_value=False), exit=below,
                       short_entry=below & ~below.shift(1, fill_value=False), short_exit=above,
                       overlays={"Upper level": up_l, "Midpoint": mid, "Lower level": lo_l})
