"""Kernel-regression strategies and UT Bot."""
import numpy as np
import pandas as pd

from indicators import (HTF_CHOICES, KERNELS, atr_by, dmi, ema, htf_apply, kernel_regression, nadaraya_watson,
                        supertrend_ex, ut_bot)
from strategies.base import Param, Signals, Strategy, register

H_KERNEL = ("Weighting shape of the regression. Laplace/Exponential put most weight on the latest bars; "
            "Gaussian/Epanechnikov spread it more evenly across the window.")
H_BW = "Number of past bars the kernel regression averages. Bigger = smoother and slower to turn."


@register
class MultiKernelRegression(Strategy):
    name = "Multi Kernel Regression (MKR)"
    category = "Kernel regression"
    source = "Multi_Kernel_Regression.py, 60min_MKR.py, 2_timeframe_MKR.py, 3_timeframe_MKR.py"
    description = ("Past-only kernel regression of the close. Its slope (rising / falling) is the signal. With higher "
                   "timeframes added, buy only when every timeframe's regression is rising and exit when any turns down "
                   "(2_timeframe_MKR / 3_timeframe_MKR). Higher timeframes use only their last completed bar; the "
                   "originals mapped the forming bar, which peeks ahead.")
    native_short = True
    params = [Param("kernel", "Laplace", "Kernel", choices=KERNELS, help=H_KERNEL),
              Param("bandwidth", 20, "Chart bandwidth", 2, 300, 1, help=H_BW),
              Param("htf1", "none", "Higher timeframe 1", choices=["none"] + HTF_CHOICES,
                    help="Optional confirming timeframe (2_timeframe_MKR: 15-min chart + 60-min)."),
              Param("bw1", 30, "HTF 1 bandwidth", 2, 300, 1, help="Bandwidth for higher timeframe 1."),
              Param("htf2", "none", "Higher timeframe 2", choices=["none"] + HTF_CHOICES,
                    help="Optional second confirming timeframe (3_timeframe_MKR: 5 / 15 / 60 min)."),
              Param("bw2", 30, "HTF 2 bandwidth", 2, 300, 1, help="Bandwidth for higher timeframe 2."),
              Param("deviations", 2.0, "Band deviations", 0.5, 5.0, 0.1, help="Width of the drawn envelope (chart only).")]
    presets = {"60min_MKR (single)": {"htf1": "none", "htf2": "none", "bandwidth": 30},
               "2_timeframe_MKR (+1 Hour)": {"htf1": "1 Hour", "bandwidth": 20, "bw1": 30, "htf2": "none"},
               "3_timeframe_MKR (+1 Hour, +4 Hour)": {"htf1": "1 Hour", "htf2": "4 Hour", "bandwidth": 14, "bw1": 20, "bw2": 30}}

    def warmup(self, p):
        return int(p["bandwidth"]) + 5

    def generate(self, df, kernel, bandwidth, htf1, bw1, htf2, bw2, deviations):
        kr = kernel_regression(df.close, bandwidth, kernel, deviations)
        sigs = [kr.slope_sign]
        for tf, bw in ((htf1, bw1), (htf2, bw2)):
            if tf != "none":
                sigs.append(htf_apply(df, tf, lambda h, bw=bw: kernel_regression(h.close, bw, kernel).slope_sign).fillna(0))
        up = pd.concat([s > 0 for s in sigs], axis=1).all(axis=1)
        dn = pd.concat([s < 0 for s in sigs], axis=1).all(axis=1)
        any_dn = pd.concat([s < 0 for s in sigs], axis=1).any(axis=1)
        any_up = pd.concat([s > 0 for s in sigs], axis=1).any(axis=1)
        return Signals(entry=up & ~up.shift(1, fill_value=False), exit=any_dn,
                       short_entry=dn & ~dn.shift(1, fill_value=False), short_exit=any_up,
                       overlays={"Kernel regression": kr.value, "Upper": kr.upper, "Lower": kr.lower})


EXIT_STYLES = ["opposite signal", "percent stop / target", "ATR stop + trailing"]


@register
class SupertrendMKR(Strategy):
    name = "Supertrend + kernel regression"
    category = "Kernel regression"
    source = "Signal_Supertrend_Gaussian.py, Two_Supertrend_Gaussian_Enhanced.py, Two_Supertrend_Improved.py"
    description = ("Heikin-Ashi Supertrend(s) plus a Multi Kernel Regression slope. Buy when every Supertrend is up AND "
                   "the regression is rising; exit on the opposite signal. Two_Supertrend_Improved adds an ADX filter "
                   "and ATR stops. The originals booked profit in parts (40% / 40% / 20%); this app exits the whole "
                   "position at one target.")
    native_short = True
    params = [Param("n_st", 1, "Number of Supertrends", 1, 2, 1, help="1 = Signal_Supertrend_Gaussian; 2 = the two-Supertrend versions."),
              Param("p1", 26, "ST1 ATR period", 2, 200, 1, help="ATR period of Supertrend 1."),
              Param("m1", 0.9, "ST1 multiplier", 0.1, 20.0, 0.1, help="Band multiplier of Supertrend 1."),
              Param("p2", 17, "ST2 ATR period", 2, 200, 1, help="ATR period of Supertrend 2 (used when there are 2)."),
              Param("m2", 0.9, "ST2 multiplier", 0.1, 20.0, 0.1, help="Band multiplier of Supertrend 2."),
              Param("kernel", "Epanechnikov", "Kernel", choices=KERNELS, help=H_KERNEL),
              Param("bandwidth", 9, "Kernel bandwidth", 2, 300, 1, help=H_BW),
              Param("adx_min", 0.0, "ADX must be above (0 = off)", 0.0, 100.0, 1.0,
                    help="Trend-strength filter from Two_Supertrend_Improved (it used 30)."),
              Param("exit_style", "percent stop / target", "Original exit style", choices=EXIT_STYLES,
                    help="Used when 'Use the strategy's exit rules' is on. percent: 0.15% stop, 0.625% target "
                         "(Signal_Supertrend_Gaussian). ATR: 2×ATR stop trailing at 1.5×ATR (Improved).")]
    presets = {"Signal_Supertrend_Gaussian (ST 26/0.9, Epanechnikov 9)":
               {"n_st": 1, "p1": 26, "m1": 0.9, "kernel": "Epanechnikov", "bandwidth": 9, "adx_min": 0.0,
                "exit_style": "percent stop / target"},
               "Two_Supertrend_Improved (17/0.9 ×2, bw 20, ADX 30)":
               {"n_st": 2, "p1": 17, "m1": 0.9, "p2": 17, "m2": 0.9, "kernel": "Epanechnikov", "bandwidth": 20,
                "adx_min": 30.0, "exit_style": "ATR stop + trailing"}}

    def exits(self, p):
        if p["exit_style"] == "percent stop / target":
            return {"stop": "percent", "stop_pct": 0.15, "target": "percent", "target_pct": 0.625}
        if p["exit_style"] == "ATR stop + trailing":
            return {"stop": "atr_trailing", "stop_atr_mult": 1.5, "stop_atr_len": 14}
        return {}

    def generate(self, df, n_st, p1, m1, p2, m2, kernel, bandwidth, adx_min, exit_style):
        pairs = [(p1, m1)] + ([(p2, m2)] if n_st >= 2 else [])
        dirs, lines = [], {}
        for i, (p, m) in enumerate(pairs, 1):
            line, d = supertrend_ex(df, p, m, True)
            dirs.append(d)
            lines[f"ST{i} ({p}, {m})"] = line
        kr = kernel_regression(df.close, bandwidth, kernel)
        st_up = pd.concat([d == 1 for d in dirs], axis=1).all(axis=1)
        st_dn = pd.concat([d == -1 for d in dirs], axis=1).all(axis=1)
        ok = (dmi(df, 14).adx > adx_min) if adx_min > 0 else pd.Series(True, index=df.index)
        buy, sell = st_up & (kr.slope_sign > 0) & ok, st_dn & (kr.slope_sign < 0) & ok
        lines["Kernel regression"] = kr.value
        return Signals(entry=buy & ~buy.shift(1, fill_value=False), exit=sell,
                       short_entry=sell & ~sell.shift(1, fill_value=False), short_exit=buy, overlays=lines)


@register
class NadarayaWatsonSupertrend(Strategy):
    name = "Nadaraya-Watson + Supertrend"
    category = "Kernel regression"
    source = "Nadaraya-Watson-Supertrend.py, Nadaraya_Watson_Live_Realistic_Backtest.py"
    description = ("Buy when Supertrend flips up and the Nadaraya-Watson rational-quadratic estimate is rising (the "
                   "faster h−2 line above the h line). Original exits: 1% stop and 2% target. The 'live realistic' "
                   "version exited on the opposite signal.")
    native_short = True
    params = [Param("st_period", 21, "Supertrend ATR period", 2, 200, 1, help="ATR period (EMA-smoothed, as in the original)."),
              Param("st_mult", 0.9, "Supertrend multiplier", 0.1, 20.0, 0.1, help="Band multiplier."),
              Param("use_ha", False, "Heikin-Ashi Supertrend", help="Build the Supertrend from Heikin-Ashi candles (the live version tested both)."),
              Param("h", 8.0, "NW lookback h", 2.5, 100.0, 0.5, help="Kernel width. Larger = smoother estimate."),
              Param("r", 8.0, "NW relative weighting r", 0.25, 50.0, 0.25,
                    help="Rational-quadratic weighting. Small r = heavier tails (far bars matter more)."),
              Param("x0", 25, "Start bar", 2, 500, 1, help="First bar used by the regression."),
              Param("exit_style", "percent stop / target", "Original exit style",
                    choices=["percent stop / target", "opposite signal"],
                    help="Used when 'Use the strategy's exit rules' is on: 1% stop / 2% target, or the opposite signal.")]

    def exits(self, p):
        if p["exit_style"] == "percent stop / target":
            return {"stop": "percent", "stop_pct": 1.0, "target": "percent", "target_pct": 2.0}
        return {}

    def generate(self, df, st_period, st_mult, use_ha, h, r, x0, exit_style):
        line, d = supertrend_ex(df, st_period, st_mult, use_ha, "hl2", "ema")
        nw = nadaraya_watson(df.close, h, r, int(x0))
        bull, bear = nw.yhat2 > nw.yhat1, nw.yhat2 < nw.yhat1
        flip_up, flip_dn = (d == 1) & (d.shift(1) == -1), (d == -1) & (d.shift(1) == 1)
        buy, sell = flip_up & bull, flip_dn & bear
        if exit_style == "percent stop / target":
            lx, sx = pd.Series(False, index=df.index), pd.Series(False, index=df.index)
        else:
            lx, sx = sell, buy
        return Signals(entry=buy, exit=lx, short_entry=sell, short_exit=sx,
                       overlays={"Supertrend": line, "NW estimate": nw.yhat1, "NW fast": nw.yhat2})


@register
class UTBot(Strategy):
    name = "UT Bot"
    category = "Kernel regression"
    source = "LinReg_UT_Bot.py, Options_UT_Bot.py and Options_ST.py (underlying index signal; option legs not ported)"
    description = ("UT Bot alerts: an ATR trailing stop that flips with price. Buy when the close crosses above the "
                   "trailing stop (and, optionally, is above an EMA); sell when it crosses below.")
    native_short = True
    params = [Param("key", 1.0, "Key value (sensitivity)", 0.1, 10.0, 0.1,
                    help="ATR multiple for the trailing stop. Lower = more signals (the optimiser settled on 0.5)."),
              Param("atr_period", 10, "ATR period", 2, 100, 1, help="ATR lookback (simple average of true range)."),
              Param("ema_period", 0, "EMA filter (0 = off)", 0, 400, 1,
                    help="If set, buys need the close above this EMA and sells below it.")]
    presets = {"UT Bot default (1, 10)": {"key": 1.0, "atr_period": 10},
               "LinReg_UT_Bot optimised (0.5, 14)": {"key": 0.5, "atr_period": 14}}

    def generate(self, df, key, atr_period, ema_period):
        u = ut_bot(df.close, atr_by(df, atr_period, "sma"), key)
        buy, sell = u.buy, u.sell
        overlays = {"UT trailing stop": u.stop}
        if ema_period:
            e = ema(df.close, ema_period)
            buy, sell = buy & (df.close > e), sell & (df.close < e)
            overlays[f"EMA {ema_period}"] = e
        return Signals(entry=buy, exit=u.sell, short_entry=sell, short_exit=u.buy, overlays=overlays)
