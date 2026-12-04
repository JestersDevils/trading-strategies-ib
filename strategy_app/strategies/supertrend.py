"""Supertrend family."""
import numpy as np
import pandas as pd

from indicators import (HTF_CHOICES, atr, dmi, ema, heikin_ashi, htf_apply,
                        kernel_atr, kmeans_atr, mcginley, rsi, source, supertrend_core, supertrend_ex,
                        trailing_pivots)
from strategies.base import Param, Signals, Strategy, register

# ----------------------------------------------------------------- shared inputs
H_PERIOD = "Number of bars used to average the true range (ATR). Longer = smoother, slower bands."
H_MULT = ("How many ATRs the bands sit away from the centre line. Bigger = fewer flips and wider stops; "
          "smaller = faster, noisier signals.")
H_HA = ("Build the bands from Heikin-Ashi candles instead of the real candles. Heikin-Ashi smooths "
        "price, so trends hold longer. Trades still fill at real prices.")
H_SRC = ("Band centre: hl2 = (high+low)/2 (the classic Supertrend), close, hlc3 = (high+low+close)/3, "
         "ohlc4 = average of all four prices.")
H_ATR = ("How ATR is smoothed: rma = Wilder (TradingView default), sma = simple average of true range, "
         "ema = exponential, range = simple average of high-low (as in TripleSupertrend.py).")
H_EMA = ("Optional trend filter: only buy when EMA(fast) > EMA(slow) (only short when below). "
         "Set either length to 0 to switch the filter off.")


def st_params(pairs, ha=True, extras=True):
    ps = []
    for i, (p, m) in enumerate(pairs, 1):
        tag = f"ST{i} " if len(pairs) > 1 else ""
        ps += [Param(f"p{i}", p, f"{tag}ATR period", 2, 200, 1, help=H_PERIOD),
               Param(f"m{i}", m, f"{tag}multiplier", 0.1, 20.0, 0.1, help=H_MULT)]
    ps.append(Param("use_ha", ha, "Heikin-Ashi candles", help=H_HA))
    if extras:
        ps += [Param("src", "hl2", "Band centre (source)", choices=["hl2", "close", "hlc3", "ohlc4"], help=H_SRC),
               Param("atr_method", "rma", "ATR smoothing", choices=["rma", "sma", "ema", "range"], help=H_ATR),
               Param("ema_fast", 0, "EMA filter fast (0 = off)", 0, 400, 1, help=H_EMA),
               Param("ema_slow", 0, "EMA filter slow (0 = off)", 0, 400, 1, help=H_EMA)]
    return ps


def _multi(df, pairs, use_ha, src="hl2", atr_method="rma", ema_fast=0, ema_slow=0):
    lines, dirs = {}, []
    for i, (period, mult) in enumerate(pairs, 1):
        line, d = supertrend_ex(df, int(period), float(mult), use_ha, src, atr_method)
        lines[f"ST{i} ({period}, {mult})"] = line
        dirs.append(d)
    up = pd.concat([d == 1 for d in dirs], axis=1).all(axis=1)
    down = pd.concat([d == -1 for d in dirs], axis=1).all(axis=1)
    any_down = pd.concat([d == -1 for d in dirs], axis=1).any(axis=1)
    any_up = pd.concat([d == 1 for d in dirs], axis=1).any(axis=1)
    bull_ok = bear_ok = pd.Series(True, index=df.index)
    if ema_fast and ema_slow:
        f, s = ema(df.close, int(ema_fast)), ema(df.close, int(ema_slow))
        bull_ok, bear_ok = (f > s).fillna(False), (f < s).fillna(False)
        lines[f"EMA {ema_fast}"], lines[f"EMA {ema_slow}"] = f, s
    long_on = up & bull_ok
    short_on = down & bear_ok
    return Signals(entry=long_on & ~long_on.shift(1, fill_value=False),
                   exit=any_down & ~any_down.shift(1, fill_value=False),
                   short_entry=short_on & ~short_on.shift(1, fill_value=False),
                   short_exit=any_up & ~any_up.shift(1, fill_value=False),
                   overlays=lines)


@register
class OneSupertrend(Strategy):
    name = "Supertrend (single)"
    category = "Supertrend"
    source = ("One_Supertrend.py, Single_Supertrend_Strategy.py, TV_SuperTrend_5Mins.py, OHLC_Supertrend.py, "
              "OHLC_Supertrend_Position_Sizing.py, supertrend_backtest_enhanced.py, supertrend_baseline_yearly_metrics.py, "
              "supertrend_heikin_ashi_strategy_30.py, supertrend_optimization_with_risk.py, benchmark_supertrend.py, "
              "6_2_Options.py, 6_2_Options_Intraday.py, 6_2_Options_Positional.py (underlying index signal)")
    description = "Buy when Supertrend flips up, sell when it flips down (short on the down flip in long/short mode)."
    native_short = True
    params = st_params([(10, 3.0)])
    presets = {
        "Classic 10 / 3": {"p1": 10, "m1": 3.0, "use_ha": False, "src": "hl2", "atr_method": "rma"},
        "One_Supertrend (HA 10 / 3)": {"p1": 10, "m1": 3.0, "use_ha": True},
        "OHLC_Supertrend (25 / 1.2)": {"p1": 25, "m1": 1.2, "use_ha": False},
        "Baseline yearly (26 / 0.8)": {"p1": 26, "m1": 0.8, "use_ha": False},
        "HA strategy 30 (24 / 0.9)": {"p1": 24, "m1": 0.9, "use_ha": True},
        "6_2 Options signal (HA 6 / 2)": {"p1": 6, "m1": 2.0, "use_ha": True},
    }

    def generate(self, df, p1, m1, use_ha, src, atr_method, ema_fast, ema_slow):
        return _multi(df, [(p1, m1)], use_ha, src, atr_method, ema_fast, ema_slow)


@register
class TwoSupertrend(Strategy):
    name = "Supertrend (two)"
    category = "Supertrend"
    source = ("Two_Supertrend.py, Two_Supertrend_Optimizer.py, Supertrend_Source_ATR_SL_Original.py, "
              "Supertrend_Source_ATR_SL_Refactor.py, Supertrend_Source_Fix_SL.py")
    description = ("Buy when both Supertrends are up (and the optional EMA filter agrees); sell as soon as either turns "
                   "down. The Supertrend_Source scripts add a source choice, an EMA filter and an ATR stop: "
                   "set those in the inputs and under Risk & exits.")
    native_short = True
    params = st_params([(9, 1.0), (21, 1.0)])
    presets = {
        "Two_Supertrend (9/1, 21/1)": {"p1": 9, "m1": 1.0, "p2": 21, "m2": 1.0, "use_ha": True},
        "Supertrend_Source (10/1, 20/2 + EMA 9/21)": {"p1": 10, "m1": 1.0, "p2": 20, "m2": 2.0,
                                                       "ema_fast": 9, "ema_slow": 21},
    }

    def generate(self, df, p1, m1, p2, m2, use_ha, src, atr_method, ema_fast, ema_slow):
        return _multi(df, [(p1, m1), (p2, m2)], use_ha, src, atr_method, ema_fast, ema_slow)


@register
class ThreeSupertrend(Strategy):
    name = "Supertrend (three)"
    category = "Supertrend"
    source = "Three_Supertrend.py, TripleSupertrend.py"
    description = "Buy when all three Supertrends are up; sell as soon as any turns down."
    native_short = True
    params = st_params([(10, 1.0), (11, 2.0), (12, 3.0)])
    presets = {
        "Three_Supertrend (10/1, 11/2, 12/3)": {"p1": 10, "m1": 1.0, "p2": 11, "m2": 2.0, "p3": 12, "m3": 3.0,
                                                "use_ha": True, "atr_method": "rma"},
        "TripleSupertrend (21/1, 14/2, 7/3, range ATR)": {"p1": 21, "m1": 1.0, "p2": 14, "m2": 2.0, "p3": 7,
                                                          "m3": 3.0, "use_ha": True, "atr_method": "range"},
    }

    def generate(self, df, p1, m1, p2, m2, p3, m3, use_ha, src, atr_method, ema_fast, ema_slow):
        return _multi(df, [(p1, m1), (p2, m2), (p3, m3)], use_ha, src, atr_method, ema_fast, ema_slow)


@register
class MultiTimeframeSupertrend(Strategy):
    name = "Supertrend multi-timeframe"
    category = "Supertrend"
    source = "Multitime_Supertrend.py, supertrend_strategy_day_week.py"
    description = ("Supertrend on the chart timeframe plus one or two higher timeframes. Long while every timeframe is "
                   "up, flat (or short) when they disagree. Higher timeframes use only their last COMPLETED bar "
                   "(the originals forward-filled the forming bar, which peeks ahead).")
    native_short = True
    params = [Param("period", 10, "ATR period (all timeframes)", 2, 200, 1, help=H_PERIOD),
              Param("mult", 3.0, "Multiplier (all timeframes)", 0.1, 20.0, 0.1, help=H_MULT),
              Param("src", "hl2", "Band centre (source)", choices=["hl2", "close", "hlc3", "ohlc4"], help=H_SRC),
              Param("htf1", "1 Week", "Higher timeframe 1", choices=HTF_CHOICES,
                    help="First confirming timeframe. Must be higher than the chart timeframe."),
              Param("htf2", "none", "Higher timeframe 2", choices=["none"] + HTF_CHOICES,
                    help="Optional second confirming timeframe (Multitime_Supertrend used hourly + daily + weekly)."),
              Param("entry_on_change", True, "Enter only when alignment starts",
                    help="On: buy on the bar the timeframes first line up. Off: buy on any bar while they are aligned.")]
    presets = {"Day / week (supertrend_strategy_day_week)": {"htf1": "1 Week", "htf2": "none"},
               "Hour / day / week (Multitime_Supertrend)": {"htf1": "1 Day", "htf2": "1 Week"}}

    def warmup(self, p):
        return int(p["period"]) * 3 + 5

    def generate(self, df, period, mult, src, htf1, htf2, entry_on_change):
        line, d0 = supertrend_ex(df, period, mult, False, src)
        dirs = [d0]
        for tf in [htf1, htf2]:
            if tf != "none":
                dirs.append(htf_apply(df, tf, lambda h: supertrend_ex(h, period, mult, False, src)[1]).fillna(0))
        up = pd.concat([d == 1 for d in dirs], axis=1).all(axis=1)
        dn = pd.concat([d == -1 for d in dirs], axis=1).all(axis=1)
        le = up & ~up.shift(1, fill_value=False) if entry_on_change else up
        se = dn & ~dn.shift(1, fill_value=False) if entry_on_change else dn
        panels = {"Trend by timeframe": {f"{['Chart', htf1, htf2][k]}": dirs[k] * (1 + 0.1 * k) for k in range(len(dirs))}}
        return Signals(entry=le, exit=~up, short_entry=se, short_exit=~dn, overlays={"Supertrend": line},
                       panels=panels, levels={"Trend by timeframe": [0.0]})


@register
class SupertrendFilters(Strategy):
    name = "Supertrend with filters"
    category = "Supertrend"
    source = "supertrend_heikin_ashi_with_filters.py"
    description = ("Heikin-Ashi Supertrend flip, taken only when EMA fast/slow and ADX confirm the trend and ATR is inside "
                   "a normal band (optional RSI filter, off in the original). Original exits: Supertrend flip plus a 1×ATR "
                   "trailing stop. The ATR band uses a trailing 100-bar average; the original used the whole sample's "
                   "mean, which peeks ahead.")
    native_short = True
    default_exits = {"stop": "atr_trailing", "stop_atr_mult": 1.0, "stop_atr_len": 24}
    params = [Param("period", 24, "ATR period", 2, 200, 1, help=H_PERIOD),
              Param("mult", 0.9, "Multiplier", 0.1, 20.0, 0.1, help=H_MULT),
              Param("ema_fast", 9, "EMA fast", 2, 200, 1, help="Fast EMA of the trend filter: buys need EMA fast > EMA slow."),
              Param("ema_slow", 21, "EMA slow", 3, 400, 1, help="Slow EMA of the trend filter."),
              Param("adx_len", 14, "ADX length", 2, 100, 1, help="Lookback for ADX (trend strength)."),
              Param("adx_min", 25.0, "ADX must be above", 0.0, 100.0, 1.0,
                    help="Only trade when ADX is above this, i.e. the market is trending. 0 disables."),
              Param("atr_low", 0.5, "Skip if ATR < × average", 0.0, 5.0, 0.1,
                    help="Skip signals when ATR is below this multiple of its average (too quiet). 0 disables."),
              Param("atr_high", 2.0, "Skip if ATR > × average", 0.0, 10.0, 0.1,
                    help="Skip signals when ATR is above this multiple of its average (too wild). 0 disables."),
              Param("rsi_len", 14, "RSI length", 2, 100, 1, help="RSI lookback for the overbought/oversold filter."),
              Param("rsi_buy_max", 100.0, "Buy only if RSI < (100 = off)", 0.0, 100.0, 1.0,
                    help="Optional: buys need RSI below this. The original had this filter switched off "
                         "(USE_RSI_FILTER = False); its suggested value was 40."),
              Param("rsi_sell_min", 0.0, "Short only if RSI > (0 = off)", 0.0, 100.0, 1.0,
                    help="Optional: shorts need RSI above this (original suggestion: 60, switched off).")]

    def generate(self, df, period, mult, ema_fast, ema_slow, adx_len, adx_min, atr_low, atr_high, rsi_len,
                 rsi_buy_max, rsi_sell_min):
        line, d = supertrend_ex(df, period, mult, True)
        flip_up, flip_dn = (d == 1) & (d.shift(1) == -1), (d == -1) & (d.shift(1) == 1)
        f, s = ema(df.close, ema_fast), ema(df.close, ema_slow)
        adx = dmi(df, adx_len)["adx"]
        a = atr(df, period)
        mean_a = a.rolling(100, min_periods=20).mean()
        vol_ok = pd.Series(True, index=df.index)
        if atr_low > 0:
            vol_ok &= a >= atr_low * mean_a
        if atr_high > 0:
            vol_ok &= a <= atr_high * mean_a
        r = rsi(df.close, rsi_len)
        buy = flip_up & (f > s) & (adx > adx_min) & vol_ok & (r < rsi_buy_max)
        sell = flip_dn & (f < s) & (adx > adx_min) & vol_ok & (r > rsi_sell_min)
        return Signals(entry=buy.fillna(False), exit=flip_dn, short_entry=sell.fillna(False), short_exit=flip_up,
                       overlays={"Supertrend": line, f"EMA {ema_fast}": f, f"EMA {ema_slow}": s},
                       panels={"ADX / RSI": {"ADX": adx, "RSI": r}}, levels={"ADX / RSI": [adx_min]})


@register
class WeeklySupertrendEMA(Strategy):
    name = "Supertrend + EMA re-entry"
    category = "Supertrend"
    source = "weekly_supertrend_ema10_backtest.py"
    description = ("Buy when Supertrend flips up. Sell when the close drops below the EMA. After an EMA exit, if "
                   "Supertrend is still up, re-enter when the close breaks above the prior bar's high. "
                   "The original ran Supertrend(10, 3) and EMA(10) on weekly bars.")
    params = [Param("period", 10, "ATR period", 2, 200, 1, help=H_PERIOD),
              Param("mult", 3.0, "Multiplier", 0.1, 20.0, 0.1, help=H_MULT),
              Param("ema_len", 10, "Exit EMA", 2, 200, 1, help="A close below this EMA exits the trade.")]

    def generate(self, df, period, mult, ema_len):
        line, d = supertrend_ex(df, period, mult, False)
        e = ema(df.close, ema_len)
        c, hi = df.close.to_numpy(), df.high.to_numpy()
        dv, ev = d.to_numpy(), e.to_numpy()
        n = len(df)
        entry, exit_ = np.zeros(n, bool), np.zeros(n, bool)
        inpos = reentry = False
        for i in range(1, n):
            if dv[i] == 0 or np.isnan(ev[i]):
                continue
            if inpos:
                if c[i] < ev[i]:
                    exit_[i], inpos, reentry = True, False, dv[i] == 1
                continue
            if dv[i - 1] == -1 and dv[i] == 1:
                entry[i], inpos, reentry = True, True, False
            elif reentry and dv[i] == 1 and c[i] > hi[i - 1]:
                entry[i], inpos, reentry = True, True, False
            elif dv[i] != 1:
                reentry = False
        return Signals(entry=pd.Series(entry, df.index), exit=pd.Series(exit_, df.index),
                       overlays={"Supertrend": line, f"EMA {ema_len}": e})


@register
class HAPullback(Strategy):
    name = "Heikin-Ashi Supertrend pullback"
    category = "Supertrend"
    source = "HA_Supertrend_Pullback_Swing_Strategy.py"
    description = ("In an established Supertrend uptrend (N green Heikin-Ashi candles), wait for a red pullback candle, "
                   "then for a green candle again. Enter with a buy-stop at that candle's Heikin-Ashi high. Exit on a "
                   "break of the prior Supertrend line or after the holding limit. Shorts mirror this.")
    native_short = True
    default_exits = {"stop": "strategy", "max_bars": 3}
    params = [Param("period", 21, "ATR period", 2, 200, 1, help=H_PERIOD),
              Param("mult", 3.0, "Multiplier", 0.1, 20.0, 0.1, help=H_MULT),
              Param("min_trend", 3, "Trend candles before pullback", 1, 20, 1,
                    help="How many same-colour Heikin-Ashi candles must form the trend before a pullback counts."),
              Param("max_hold", 3, "Max bars held", 0, 100, 1,
                    help="Time exit used when 'Use the strategy's exit rules' is on (the original used 3 bars)."),
              Param("pending_bars", 0, "Keep buy-stop for (bars, 0 = until trend ends)", 0, 100, 1,
                    help="How long the entry stop order stays active. 0 = as in the original: until the Supertrend "
                         "direction changes or a new setup replaces it.")]

    def exits(self, p):
        return {"stop": "strategy", "max_bars": int(p["max_hold"])}

    def generate(self, df, period, mult, min_trend, max_hold, pending_bars):
        ha = heikin_ashi(df)
        line, d = supertrend_ex(df, period, mult, True)
        green, red = (ha.close > ha.open).to_numpy(), (ha.close < ha.open).to_numpy()
        dv = d.to_numpy()
        n = len(df)
        long_c, short_c = np.zeros(n, bool), np.zeros(n, bool)
        state = cnt = pull = 0
        for i in range(n):                       # same state machine as build_setup_signals()
            if dv[i] == 1:
                if green[i]:
                    if state == 2 and pull > 0:
                        long_c[i] = True
                    state, cnt, pull = 1, cnt + 1, 0
                elif red[i] and state == 1 and cnt >= min_trend:
                    state, pull = 2, pull + 1
                else:
                    state = cnt = pull = 0
            elif dv[i] == -1:
                if red[i]:
                    if state == -2 and pull > 0:
                        short_c[i] = True
                    state, cnt, pull = -1, cnt + 1, 0
                elif green[i] and state == -1 and cnt >= min_trend:
                    state, pull = -2, pull + 1
                else:
                    state = cnt = pull = 0
            else:
                state = cnt = pull = 0
        lc, sc = pd.Series(long_c, df.index), pd.Series(short_c, df.index)
        # keep the stop order alive for `pending_bars` while the trend is unchanged
        lim = int(pending_bars) - 1 if pending_bars else None
        trend_id = (d != d.shift(1)).cumsum()            # an order never survives a trend change
        lstop = ha.high.where(lc).groupby(trend_id).ffill(limit=lim)
        sstop = ha.low.where(sc).groupby(trend_id).ffill(limit=lim)
        lactive = lstop.notna() & (d == 1)
        sactive = sstop.notna() & (d == -1)
        # The original exits only via the Supertrend stop and the time limit; the trend-change exit below is a
        # fallback for when the strategy's exit rules are switched off (the stop normally fires first).
        return Signals(entry=lactive, exit=(d == -1),
                       short_entry=sactive, short_exit=(d == 1),
                       entry_stop=lstop.where(lactive), short_entry_stop=sstop.where(sactive),
                       long_stop=line.where(d == 1), short_stop=line.where(d == -1),
                       overlays={"Supertrend (HA)": line})


@register
class McGinleySupertrend(Strategy):
    name = "McGinley Dynamic Supertrend"
    category = "Supertrend"
    source = "McGinley_Dynamic_Supertrend_Strategy.py, McGinley_Dynamic_Supertrend_Optimizer.py"
    description = ("Supertrend whose bands sit around a McGinley Dynamic line of Heikin-Ashi closes. The multiplier "
                   "widens when ATR is above its own average. Optional higher-timeframe trend filter. Long only, as "
                   "in the equity edition.")
    params = [Param("period", 14, "ATR period", 2, 200, 1, help=H_PERIOD),
              Param("mult", 2.0, "Base multiplier", 0.1, 20.0, 0.1,
                    help="Multiplier before scaling. Effective multiplier = base × ATR / EMA(ATR)."),
              Param("rolling", 20, "ATR average length", 2, 200, 1,
                    help="EMA length of ATR used to scale the multiplier up in volatile periods."),
              Param("mg_len", 14, "McGinley length", 2, 200, 1,
                    help="McGinley Dynamic length. It adapts its speed to price, hugging it closer in fast markets."),
              Param("htf", "none", "Higher-timeframe filter", choices=["none"] + HTF_CHOICES,
                    help="Only buy when the same Supertrend on this higher timeframe is up (last completed bar).")]

    def generate(self, df, period, mult, rolling, mg_len, htf):
        def calc(x):
            ha = heikin_ashi(x)
            mg = mcginley(ha.close, int(mg_len))
            tr = pd.concat([ha.high - ha.low, (ha.high - ha.close.shift(1)).abs(),
                            (ha.low - ha.close.shift(1)).abs()], axis=1).max(axis=1)
            a = tr.ewm(alpha=1 / period, adjust=False).mean()
            ra = a.ewm(span=rolling, adjust=False).mean()
            m = (mult * a / ra).fillna(mult).to_numpy()
            line, d = supertrend_core(ha.close, mg, a, m)
            return pd.Series(line, x.index), pd.Series(d, x.index), mg
        line, d, mg = calc(df)
        ok = pd.Series(True, index=df.index)
        if htf != "none":
            ok = htf_apply(df, htf, lambda h: calc(h)[1]) == 1
        up = (d == 1) & ok
        return Signals(entry=up & ~up.shift(1, fill_value=False), exit=(d == -1) & (d.shift(1) == 1),
                       overlays={"Supertrend": line, "McGinley": mg})


@register
class KernelSupertrend(Strategy):
    name = "Kernel-ATR Supertrend"
    category = "Supertrend"
    source = "Kernel_Smoothed_Supertrend_Original.py, Adaptive_Bandwidth_Supertrend.py"
    description = ("Supertrend on Heikin-Ashi candles where ATR is a kernel-weighted average of true range. With "
                   "'Adaptive bandwidth' > 0 the kernel widens as price moves away from the Supertrend line "
                   "(Adaptive_Bandwidth_Supertrend).")
    native_short = True
    params = [Param("mult", 3.0, "Multiplier", 0.1, 20.0, 0.1, help=H_MULT),
              Param("bandwidth", 14, "Kernel bandwidth", 2, 200, 1,
                    help="How many bars of true range the kernel averages. Larger = smoother ATR."),
              Param("kernel", "Gaussian", "Kernel", choices=["Gaussian", "Epanechnikov", "Laplace"],
                    help="Shape of the weighting: Gaussian (smooth bell), Epanechnikov (cut-off parabola), "
                         "Laplace (sharp peak, more weight on recent bars)."),
              Param("adaptive", 0.0, "Adaptive bandwidth factor", 0.0, 5.0, 0.1,
                    help="0 = fixed bandwidth. >0: bandwidth × (1 + factor × distance from the line in ATRs), "
                         "clipped to 5..100.")]

    def generate(self, df, mult, bandwidth, kernel, adaptive):
        ha = heikin_ashi(df)
        hl2 = (ha.high + ha.low) / 2
        if adaptive <= 0:
            a = kernel_atr(df, bandwidth, kernel)
        else:
            # Recompute the bandwidth from the previous bar's distance to a fixed-bandwidth Supertrend.
            a0 = kernel_atr(df, bandwidth, kernel)
            line0, _ = supertrend_core(ha.close, hl2, a0, mult)
            dist = ((ha.close - pd.Series(line0, df.index)).abs() / a0).shift(1)
            bws = (bandwidth * (1 + adaptive * dist)).clip(5, 100).round().fillna(bandwidth).astype(int)
            cache = {b: kernel_atr(df, b, kernel) for b in sorted(set(bws))}
            a = pd.Series([cache[b].iat[i] for i, b in enumerate(bws)], index=df.index)
        line, d = supertrend_core(ha.close, hl2, a, mult)
        line, d = pd.Series(line, df.index), pd.Series(d, df.index)
        return Signals(entry=(d == 1) & (d.shift(1) == -1), exit=(d == -1) & (d.shift(1) == 1),
                       overlays={"Kernel Supertrend": line})


@register
class MLAdaptiveSupertrend(Strategy):
    name = "ML Adaptive Supertrend (k-means)"
    category = "Supertrend"
    source = ("Algoalpha_Adaptive_Supertrend.py, MLAdaptiveSuperTrend.py, adaptive_supertrend_Algo.py, "
              "adaptive_supertrend_Algo_improved.py, adaptive_supertrend_Algo_stoploss.py, adaptive_supertrend_backtest.py, "
              "adaptive_supertrend_possize_full.py")
    description = ("AlgoAlpha's Machine-Learning Adaptive SuperTrend: on every bar, k-means groups the last N ATR values "
                   "into high / medium / low volatility, and the centroid of the current bar's group replaces ATR in the "
                   "Supertrend. Buy on an up flip, sell on a down flip. The _stoploss and _possize scripts add a stop and "
                   "sizing, which map to Risk & exits.")
    native_short = True
    params = [Param("atr_len", 10, "ATR length", 2, 100, 1, help="ATR lookback fed to the clustering."),
              Param("factor", 3.0, "Multiplier", 0.1, 20.0, 0.1, help=H_MULT),
              Param("training", 100, "Training window (bars)", 20, 1000, 10,
                    help="How many recent ATR values k-means clusters on every bar."),
              Param("highvol", 0.75, "High-vol start percentile", 0.0, 1.0, 0.05,
                    help="Initial guess for the high-volatility centroid, as a fraction of the ATR range."),
              Param("midvol", 0.5, "Mid-vol start percentile", 0.0, 1.0, 0.05,
                    help="Initial guess for the medium-volatility centroid."),
              Param("lowvol", 0.25, "Low-vol start percentile", 0.0, 1.0, 0.05,
                    help="Initial guess for the low-volatility centroid.")]

    def warmup(self, p):
        return int(p["training"]) + int(p["atr_len"]) + 5

    def generate(self, df, atr_len, factor, training, highvol, midvol, lowvol):
        km = kmeans_atr(df, atr_len, training, highvol, midvol, lowvol)
        line, d = supertrend_core(df.close, (df.high + df.low) / 2, km.atr, factor)
        line, d = pd.Series(line, df.index), pd.Series(d, df.index)
        return Signals(entry=(d == 1) & (d.shift(1) == -1), exit=(d == -1) & (d.shift(1) == 1),
                       overlays={"Adaptive Supertrend": line},
                       panels={"Volatility cluster (0 high, 2 low)": {"Cluster": km.cluster}})


@register
class ZigzagSupertrend(Strategy):
    name = "ZigZag + Supertrend"
    category = "Supertrend"
    source = "Zigzag_Supertrend_Optimizer.py, Zigzag_Supertrend_Optimizer_New.py"
    description = ("Heikin-Ashi Supertrend direction, confirmed by the label of the latest swing pivot (found with a "
                   "trailing window only). Trend-following mode buys an uptrend after a low pivot (HL or LL); "
                   "mean-reversion mode buys after a high pivot. Exit when Supertrend turns down.")
    native_short = True
    params = [Param("period", 10, "ATR period", 2, 200, 1, help=H_PERIOD),
              Param("mult", 3.0, "Multiplier", 0.1, 20.0, 0.1, help=H_MULT),
              Param("depth", 12, "Pivot depth", 2, 50, 1,
                    help="A pivot high must be the highest high of the last 2×depth+1 bars (lows likewise)."),
              Param("backstep", 2, "Pivot backstep", 0, 20, 1, help="Bars to skip after a pivot before looking for the next."),
              Param("mode", "trend_following", "Confirmation", choices=["trend_following", "mean_reversion", "any"],
                    help="trend_following: buy uptrends after HL/LL pivots, short downtrends after HH/LH. "
                         "mean_reversion: the opposite. any: Supertrend alone.")]

    def generate(self, df, period, mult, depth, backstep, mode):
        ha = heikin_ashi(df)
        line, d = supertrend_ex(df, period, mult, True)
        piv = trailing_pivots(ha.high, ha.low, int(depth), int(backstep))
        lab = piv.last_label
        lows, highs = lab.isin(["HL", "LL"]), lab.isin(["HH", "LH"])
        if mode == "trend_following":
            bok, sok = lows, highs
        elif mode == "mean_reversion":
            bok, sok = highs, lows
        else:
            bok = sok = pd.Series(True, index=df.index)
        up_on, dn_on = (d == 1) & bok, (d == -1) & sok
        return Signals(entry=up_on & ~up_on.shift(1, fill_value=False), exit=(d == -1),
                       short_entry=dn_on & ~dn_on.shift(1, fill_value=False), short_exit=(d == 1),
                       overlays={"Supertrend (HA)": line})
