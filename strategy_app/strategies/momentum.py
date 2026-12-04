"""Momentum, oscillator and breakout strategies."""
import numpy as np
import pandas as pd

from indicators import (HTF_CHOICES, crossed_above, crossed_below, dmi, ema, htf_apply, linreg, prior_daily_rsi,
                        prior_weekly_rsi, rsi, rsi_adaptive_wilder, rsi_sma, sma, sma_atr, stoch_rsi, stochastic,
                        trailing_pivots, true_range, zigzag_confirmed)
from strategies.base import Param, Signals, Strategy, register


@register
class RSIMultiTimeframe(Strategy):
    name = "RSI multi-timeframe"
    category = "RSI & oscillators"
    source = "RSI_60_D_W_Buy_Only.py, RSI_D_W_H.py, rsi_crossover_optimizer.py"
    description = ("Buy when the chart-timeframe RSI crosses above its entry level while the last completed daily and "
                   "weekly RSIs are above their floors. Sell when the chosen RSI crosses back below its exit level. "
                   "The original ran 60-minute bars.")
    params = [Param("length", 14, "RSI length", 2, 50, 1, help="Lookback for all three RSIs (Wilder)."),
              Param("base_entry", 35.0, "Chart RSI entry cross", 5.0, 95.0, 1.0,
                    help="Buy when the chart-timeframe RSI crosses up through this level."),
              Param("daily_floor", 28.0, "Daily RSI must be >", 0.0, 95.0, 1.0,
                    help="Yesterday's daily RSI must be above this."),
              Param("weekly_floor", 30.0, "Weekly RSI must be >", 0.0, 95.0, 1.0,
                    help="Last completed week's RSI must be above this."),
              Param("exit_on", "daily", "Exit uses", choices=["daily", "chart"],
                    help="Which RSI the exit watches: the prior daily RSI (original) or the chart-timeframe RSI."),
              Param("exit_level", 72.0, "Exit when RSI crosses below", 5.0, 99.0, 1.0,
                    help="Sell when the chosen RSI crosses down through this level.")]

    def warmup(self, p):
        return int(p["length"]) * 3 + 5

    def generate(self, df, length, base_entry, daily_floor, weekly_floor, exit_on, exit_level):
        base = rsi(df.close, int(length))
        d = prior_daily_rsi(df.close, int(length))
        w = prior_weekly_rsi(df.close, int(length))
        entry = crossed_above(base, base_entry) & (d > daily_floor) & (w > weekly_floor)
        exit_src = d if exit_on == "daily" else base
        return Signals(entry=entry.fillna(False), exit=crossed_below(exit_src, exit_level),
                       panels={"RSI": {"Chart RSI": base, "Daily RSI (prior)": d, "Weekly RSI (prior)": w}},
                       levels={"RSI": [base_entry, exit_level]})


@register
class RSIThreshold(Strategy):
    name = "RSI threshold"
    category = "RSI & oscillators"
    source = "60Mins_RSI_Optimize.py, RSI_Analysis.py"
    description = ("Momentum mode (60Mins_RSI_Optimize): long while RSI is above the band, exit when it drops below. "
                   "Mean-reversion mode (RSI_Analysis): buy when RSI is below the lower limit, sell (or short) when it "
                   "is above the upper limit.")
    native_short = True
    params = [Param("mode", "momentum", "Mode", choices=["momentum", "mean_reversion"],
                    help="momentum: be long while RSI > band. mean_reversion: buy oversold, sell overbought."),
              Param("length", 9, "RSI length", 2, 50, 1, help="RSI lookback."),
              Param("band", 51.0, "Momentum band", 1.0, 99.0, 1.0, help="Momentum mode: long while RSI is above this."),
              Param("lower", 30.0, "Oversold limit", 1.0, 99.0, 1.0, help="Mean-reversion mode: buy when RSI is below this."),
              Param("upper", 70.0, "Overbought limit", 1.0, 99.0, 1.0, help="Mean-reversion mode: exit (or short) above this."),
              Param("rsi_type", "wilder", "RSI type", choices=["wilder", "simple"],
                    help="wilder = TA-Lib / TradingView RSI. simple = rolling-mean gains/losses (RSI_Analysis.py).")]

    def generate(self, df, mode, length, band, lower, upper, rsi_type):
        r = rsi(df.close, length) if rsi_type == "wilder" else rsi_sma(df.close, length)
        if mode == "momentum":
            on = (r > band).fillna(False)
            return Signals(entry=on & ~on.shift(1, fill_value=False), exit=~on & on.shift(1, fill_value=False),
                           short_entry=pd.Series(False, index=df.index), short_exit=pd.Series(False, index=df.index),
                           panels={"RSI": {"RSI": r}}, levels={"RSI": [band]})
        lo, hi = (r < lower).fillna(False), (r > upper).fillna(False)
        return Signals(entry=lo, exit=hi, short_entry=hi, short_exit=lo,
                       panels={"RSI": {"RSI": r}}, levels={"RSI": [lower, upper]})


@register
class AdaptiveRSI(Strategy):
    name = "Adaptive RSI"
    category = "RSI & oscillators"
    source = "adaptive_rsi_strategy.py, Adaptive_indicators.py"
    description = ("RSI whose length and oversold/overbought levels adapt to volatility (ATR / average ATR). Buy when it "
                   "is below its adaptive lower level; exit when it rises above 50. Original exits add a 2×ATR stop "
                   "sized at 1% risk.")
    default_exits = {"stop": "atr", "stop_atr_mult": 2.0, "sizing": "risk_percent", "risk_percent": 1.0}
    params = [Param("n_base", 14, "Base length", 2, 100, 1, help="RSI length when volatility is average."),
              Param("n_min", 7, "Min length", 2, 100, 1, help="Shortest RSI length allowed."),
              Param("n_max", 40, "Max length", 3, 200, 1, help="Longest RSI length allowed."),
              Param("s", 0.5, "Length sensitivity", 0.0, 5.0, 0.1,
                    help="Length = base × (1 + s × (ATR ratio − 1)): how much volatility stretches the RSI length."),
              Param("a", 0.5, "Level sensitivity", 0.0, 5.0, 0.1,
                    help="Lower level = 30 − a × (ATR ratio − 1) × 10: oversold gets deeper when volatile."),
              Param("exit_level", 50.0, "Exit above", 1.0, 99.0, 1.0, help="Sell when the adaptive RSI goes above this.")]

    def generate(self, df, n_base, n_min, n_max, s, a, exit_level):
        at = sma_atr(df, 14)
        v = (at / at.rolling(50, min_periods=1).mean()).fillna(1.0)
        n_t = (n_base * (1 + s * (v - 1.0))).round().clip(n_min, n_max).astype(int)
        cols = {n: rsi_adaptive_wilder(df.close, n).to_numpy() for n in range(int(n_min), int(n_max) + 1)}
        ind = pd.Series([cols[n][i] for i, n in enumerate(n_t)], index=df.index)
        lower = 30 - a * (v - 1.0) * 10
        return Signals(entry=ind < lower, exit=ind > exit_level,
                       panels={"Adaptive RSI": {"RSI": ind, "Adaptive lower": lower}},
                       levels={"Adaptive RSI": [exit_level]})


@register
class StochRSICross(Strategy):
    name = "StochRSI cross"
    category = "RSI & oscillators"
    source = "ADX_StochRSI.py, StochRSI_DMI.py"
    description = ("Buy when StochRSI %K crosses above %D. With a higher timeframe set, its %K must also be above its %D "
                   "(StochRSI_DMI). Optional ADX filter (ADX_StochRSI computed DMI/ADX alongside). Sell on the opposite "
                   "cross.")
    native_short = True
    params = [Param("rsi_len", 9, "RSI length", 2, 50, 1, help="RSI lookback inside StochRSI."),
              Param("stoch_len", 9, "Stochastic length", 2, 50, 1, help="Window for the RSI's min/max."),
              Param("k", 3, "%K smoothing", 1, 20, 1, help="SMA applied to raw StochRSI."),
              Param("d", 3, "%D smoothing", 1, 20, 1, help="SMA of %K (the signal line)."),
              Param("htf", "none", "Confirming timeframe", choices=["none"] + HTF_CHOICES,
                    help="Optional higher timeframe whose StochRSI must agree (its last completed bar)."),
              Param("adx_min", 0.0, "ADX must be above (0 = off)", 0.0, 100.0, 1.0,
                    help="Only trade when ADX(14) is above this level.")]

    def generate(self, df, rsi_len, stoch_len, k, d, htf, adx_min):
        s = stoch_rsi(df.close, rsi_len, stoch_len, k, d)
        up, dn = crossed_above(s.k, s.d), crossed_below(s.k, s.d)
        bull_ok = bear_ok = pd.Series(True, index=df.index)
        if htf != "none":
            h = htf_apply(df, htf, lambda x: stoch_rsi(x.close, rsi_len, stoch_len, k, d))
            bull_ok, bear_ok = h.k > h.d, h.k < h.d
        if adx_min > 0:
            adx = dmi(df, 14).adx
            bull_ok, bear_ok = bull_ok & (adx > adx_min), bear_ok & (adx > adx_min)
        return Signals(entry=up & bull_ok, exit=dn, short_entry=dn & bear_ok, short_exit=up,
                       panels={"StochRSI": {"%K": s.k, "%D": s.d}}, levels={"StochRSI": [20.0, 80.0]})


@register
class StochRSIDailyDMI(Strategy):
    name = "StochRSI daily + DMI"
    category = "RSI & oscillators"
    source = "STRSI_ADX_New.py, DI_STOCH_Min_Day_Nifty_Options.py (underlying signal)"
    description = ("Daily StochRSI (%K vs %D, last completed day) sets the bias; chart-timeframe +DI vs −DI confirms. Buy "
                   "when both are bullish, exit when both turn bearish. Shorts mirror this.")
    native_short = True
    params = [Param("htf", "1 Day", "Bias timeframe", choices=HTF_CHOICES, help="Timeframe of the StochRSI bias."),
              Param("stoch_len", 17, "StochRSI length", 2, 50, 1, help="Stochastic and RSI length (the original used 17 for both)."),
              Param("di_len", 14, "DI length", 2, 100, 1, help="Lookback of +DI / −DI on the chart timeframe.")]

    def generate(self, df, htf, stoch_len, di_len):
        h = htf_apply(df, htf, lambda x: stoch_rsi(x.close, stoch_len, stoch_len, 3, 3))
        dd = dmi(df, di_len)
        day_up, day_dn = h.k > h.d, h.k < h.d
        m_up, m_dn = dd.plus_di > dd.minus_di, dd.plus_di < dd.minus_di
        bull, bear = day_up & m_up, day_dn & m_dn
        return Signals(entry=bull & ~bull.shift(1, fill_value=False), exit=bear,
                       short_entry=bear & ~bear.shift(1, fill_value=False), short_exit=bull,
                       panels={"Daily StochRSI (prior)": {"%K": h.k, "%D": h.d},
                               "DMI": {"+DI": dd.plus_di, "−DI": dd.minus_di}})


@register
class RSIMACDStoch(Strategy):
    name = "RSI + MACD + Stochastic"
    category = "RSI & oscillators"
    source = "momentum_trading.py"
    description = ("Buy when RSI is oversold, MACD is above its signal line and Stochastic %K is oversold, all at once. "
                   "Sell when all three show the opposite (overbought).")
    params = [Param("rsi_len", 14, "RSI length", 2, 50, 1, help="RSI lookback (simple averages, as in the original)."),
              Param("rsi_th", 30.0, "RSI oversold", 1.0, 50.0, 1.0, help="Buy needs RSI below this; sell needs RSI above 100 − this."),
              Param("macd_fast", 12, "MACD fast", 2, 50, 1, help="MACD fast EMA."),
              Param("macd_slow", 26, "MACD slow", 5, 100, 1, help="MACD slow EMA."),
              Param("macd_sig", 9, "MACD signal", 2, 50, 1, help="MACD signal EMA."),
              Param("stoch_k", 14, "Stochastic %K", 2, 50, 1, help="Stochastic lookback."),
              Param("stoch_th", 20.0, "Stochastic oversold", 1.0, 50.0, 1.0, help="Buy needs %K below this; sell needs %K above 100 − this.")]

    def generate(self, df, rsi_len, rsi_th, macd_fast, macd_slow, macd_sig, stoch_k, stoch_th):
        r = rsi_sma(df.close, rsi_len)
        macd = df.close.ewm(span=macd_fast, adjust=False).mean() - df.close.ewm(span=macd_slow, adjust=False).mean()
        sig = macd.ewm(span=macd_sig, adjust=False).mean()
        st = stochastic(df, stoch_k, 3)
        buy = (r < rsi_th) & (macd > sig) & (st.k < stoch_th)
        sell = (r > 100 - rsi_th) & (macd < sig) & (st.k > 100 - stoch_th)
        return Signals(entry=buy.fillna(False), exit=sell.fillna(False),
                       panels={"RSI / Stochastic": {"RSI": r, "%K": st.k}}, levels={"RSI / Stochastic": [rsi_th, 100 - rsi_th]})


@register
class SqueezeMomentum(Strategy):
    name = "Squeeze Momentum"
    category = "RSI & oscillators"
    source = ("Squeeze_Momentum_Strategy_v1.py, squeeze_momentum_strategy_v2.py ... v7.py, TV_SqzMom_5Mins.py "
              "(LazyBear)")
    description = ("LazyBear Squeeze: Bollinger Bands inside Keltner Channels = squeeze on. 'v1' rule: buy when the "
                   "squeeze releases with positive, rising momentum, or when momentum crosses above zero just after a "
                   "squeeze; sell when momentum is negative and falling (v1, v2). 'v3+' rule (v3 to v7): buy on the "
                   "bar the squeeze turns off with rising positive momentum, or a zero cross above the 5-bar average "
                   "after a recent squeeze; sell after two falling bars, a zero cross down, or weak negative momentum. "
                   "v7 adds a 3% stop and 6% target. 'TradingView colours' rule (TV_SqzMom): buy on a lime bar while "
                   "the squeeze is off, sell on a red bar.")
    native_short = True
    params = [Param("rule", "v1", "Signal rule", choices=["v1", "v3+", "TradingView colours"],
                    help="Which of the original scripts' entry/exit rules to use."),
              Param("bb_length", 20, "BB length", 5, 100, 1, help="Bollinger Band length."),
              Param("bb_mult", 2.0, "BB mult", 0.5, 5.0, 0.1, help="Bollinger Band width in standard deviations."),
              Param("kc_length", 20, "KC length", 5, 100, 1, help="Keltner Channel length (also the momentum length)."),
              Param("kc_mult", 1.5, "KC mult", 0.5, 5.0, 0.1, help="Keltner Channel width in ATRs."),
              Param("use_tr", True, "Use true range for KC",
                    help="Keltner width from true range (on) or plain high−low (off).")]
    presets = {"v1 (BB 2.0 / KC 1.5)": {"rule": "v1", "bb_mult": 2.0},
               "v3 to v7 rule (BB 2.0 / KC 1.5)": {"rule": "v3+", "bb_mult": 2.0},
               "TV_SqzMom (BB 1.5 / KC 1.5)": {"rule": "TradingView colours", "bb_mult": 1.5}}

    def exits(self, p):
        return {"stop": "percent", "stop_pct": 3.0, "target": "percent", "target_pct": 6.0} if p["rule"] == "v3+" else {}

    def generate(self, df, rule, bb_length, bb_mult, kc_length, kc_mult, use_tr):
        c = df.close
        basis, dev = sma(c, bb_length), bb_mult * c.rolling(bb_length).std()
        kc_mid = sma(c, kc_length)
        rng_src = true_range(df) if use_tr else (df.high - df.low)
        rng = rng_src.rolling(kc_length).mean()
        sqz_on = ((basis - dev) > (kc_mid - rng * kc_mult)) & ((basis + dev) < (kc_mid + rng * kc_mult))
        sqz_off = ((basis - dev) < (kc_mid - rng * kc_mult)) & ((basis + dev) > (kc_mid + rng * kc_mult))
        avg = ((df.high.rolling(kc_length).max() + df.low.rolling(kc_length).min()) / 2 + kc_mid) / 2
        mom = linreg(c - avg, kc_length)
        rising = mom > mom.shift(1)
        if rule == "v1":
            entry = ((sqz_off | sqz_off.shift(1, fill_value=False)) & (mom > 0) & rising) | (
                crossed_above(mom, 0.0) & (sqz_on.astype(int).rolling(5).sum() > 0))
            exit_ = ((mom < 0) & ~rising) | crossed_below(mom, 0.0)
            s_entry = ((sqz_off | sqz_off.shift(1, fill_value=False)) & (mom < 0) & ~rising) | (
                crossed_below(mom, 0.0) & (sqz_on.astype(int).rolling(5).sum() > 0))
            s_exit = ((mom > 0) & rising) | crossed_above(mom, 0.0)
        elif rule == "v3+":
            release = ~sqz_on & sqz_on.shift(1, fill_value=False)
            recent = sqz_on.astype(int).rolling(3).sum() > 0
            entry = (release & (mom > 0) & rising) | (
                crossed_above(mom, 0.0) & recent & (mom > mom.rolling(5).mean()))
            falling = ~rising
            two_bar = falling & falling.shift(1, fill_value=False) & (mom > 0) & (mom.shift(1) > 0)
            exit_ = two_bar | crossed_below(mom, 0.0) | ((mom < 0) & falling & (mom < mom.rolling(3).mean()))
            s_entry = (release & (mom < 0) & falling) | (
                crossed_below(mom, 0.0) & recent & (mom < mom.rolling(5).mean()))
            s_exit = (rising & rising.shift(1, fill_value=False) & (mom < 0) & (mom.shift(1) < 0)) | crossed_above(mom, 0.0)
        else:
            gray = sqz_off                       # squeeze released
            lime, red = (mom > 0) & rising, (mom < 0) & (mom < mom.shift(1))
            entry, exit_ = gray & lime, gray & red
            s_entry, s_exit = exit_, entry
        return Signals(entry=entry.fillna(False), exit=exit_.fillna(False), short_entry=s_entry.fillna(False),
                       short_exit=s_exit.fillna(False),
                       panels={"Momentum": {"Histogram": mom,
                                            "Squeeze on (markers)": pd.Series(0.0, index=df.index).where(sqz_on)}},
                       levels={"Momentum": [0.0]})


@register
class ZigZagBreakout(Strategy):
    name = "ZigZag breakout"
    category = "Breakouts"
    source = "zigzag_strategy.py (non-repainting; entry bug fixed), ZigZag_Strategy_HA.py, ZigZag_Strategy_Buy.py, zigzag_labeler.py"
    description = ("Non-repainting ZigZag with threshold max(α·ATR, β·median|Δclose|). 'breakout' mode buys a close above "
                   "the last confirmed swing high. 'higher low' mode (ZigZag_Strategy_Buy) buys when a confirmed swing "
                   "low is higher than the previous one. Sell on a break below the last swing low, or optionally when a "
                   "new swing high is confirmed (a pullback of one threshold from the peak).")
    params = [Param("mode", "breakout", "Entry mode", choices=["breakout", "higher low"],
                    help="breakout: buy new highs above the last swing high. higher low: buy when a higher swing low confirms."),
              Param("atr_len", 14, "ATR length", 2, 100, 1, help="ATR lookback for the swing threshold."),
              Param("med_len", 50, "Median window", 5, 300, 1, help="Window of the median absolute close-to-close move."),
              Param("alpha", 1.0, "α (ATR)", 0.1, 10.0, 0.1, help="Threshold = max(α × ATR, β × median move). Bigger = fewer, larger swings."),
              Param("beta", 1.0, "β (median move)", 0.0, 10.0, 0.1, help="Weight of the median close-to-close move in the threshold."),
              Param("buffer_pct", 0.1, "Breakout buffer %", 0.0, 5.0, 0.05,
                    help="The close must clear the swing level by this % (filters tiny pokes)."),
              Param("exit_on_pullback", True, "Exit when a new swing high confirms",
                    help="Also sell as soon as price falls one threshold from the peak (a swing high confirms).")]

    def warmup(self, p):
        return max(int(p["atr_len"]), int(p["med_len"])) + 5

    def generate(self, df, mode, atr_len, med_len, alpha, beta, buffer_pct, exit_on_pullback):
        tr = true_range(df).rolling(int(atr_len), min_periods=1).mean()
        med = df.close.diff().abs().rolling(int(med_len), min_periods=1).median()
        th = np.maximum(alpha * tr, beta * med).clip(lower=1e-9)
        z = zigzag_confirmed(df.close, th)
        buf = buffer_pct / 100.0
        hi_lvl, lo_lvl = z.last_high * (1 + buf), z.last_low * (1 - buf)
        if mode == "breakout":
            entry = (df.close > hi_lvl) & (df.close.shift(1) <= hi_lvl)
        else:
            lows_at = z.last_low.where(z.low_confirmed).dropna()
            prior = lows_at.shift(1).reindex(df.index)          # previous confirmed low, on confirmation bars
            entry = z.low_confirmed & (z.last_low > prior)
        exit_ = (df.close < lo_lvl) & (df.close.shift(1) >= lo_lvl)
        if exit_on_pullback:
            exit_ |= z.high_confirmed
        return Signals(entry=entry.fillna(False), exit=exit_.fillna(False),
                       overlays={"Last swing high": z.last_high, "Last swing low": z.last_low})


@register
class FiftyTwoWeekHigh(Strategy):
    name = "52-week high breakout"
    category = "Breakouts"
    source = "52-Week_High_Breakout.py, BOH Filter.py (the BOH filter is an option here)"
    description = ("Buy when the close makes a new N-bar high (252 bars = 52 weeks on daily data) with SMA "
                   "10 > 20 > 50 > 100 alignment. Sell when the close falls below the exit SMA.")
    params = [Param("lookback", 252, "High lookback (bars)", 20, 600, 1, help="Bars in the rolling high to beat (252 ≈ one year of days)."),
              Param("exit_sma", 20, "Exit SMA", 5, 200, 1, help="Sell when the close falls below this SMA."),
              Param("require_alignment", True, "Require SMA 10>20>50>100",
                    help="Only buy when the 10/20/50/100 SMAs are stacked upward and the close is above SMA 10."),
              Param("boh_filter", False, "Bottom-out filter (BOH)",
                    help="FabTrader's BOH filter: only buy if the lookback LOW happened more recently than the lookback HIGH.")]

    def warmup(self, p):
        return max(int(p["lookback"]), 100) + 1

    def generate(self, df, lookback, exit_sma, require_alignment, boh_filter):
        c = df.close
        lb = int(lookback)
        prior_high = df.high.rolling(lb).max().shift(1)
        entry = c > prior_high
        s10, s20, s50, s100 = (sma(c, n) for n in (10, 20, 50, 100))
        if require_alignment:
            entry &= (c > s10) & (s10 > s20) & (s20 > s50) & (s50 > s100)
        if boh_filter:
            hi_age = df.high.rolling(lb).apply(lambda x: len(x) - 1 - np.argmax(x), raw=True)
            lo_age = df.low.rolling(lb).apply(lambda x: len(x) - 1 - np.argmin(x), raw=True)
            entry &= lo_age < hi_age
        ex = sma(c, int(exit_sma))
        return Signals(entry=entry.fillna(False), exit=(c < ex).fillna(False),
                       overlays={f"{lookback}-bar high": prior_high, f"SMA {exit_sma} (exit)": ex})


@register
class VATR(Strategy):
    name = "Volatility-adjusted ATR breakout (VATR)"
    category = "Breakouts"
    source = "vatr_strategy.py, Adaptive_indicators.py"
    description = ("Breakout level = prior N-bar high + m·ATR, where m grows with volatility. Buy on a close above it; "
                   "exit when the close falls below an adaptive ATR trailing level. Original exits add a 2×ATR stop "
                   "sized at 1% risk. Fixed: the original compared the close with a high that included the same bar, "
                   "so it could never trigger.")
    default_exits = {"stop": "atr", "stop_atr_mult": 2.0, "sizing": "risk_percent", "risk_percent": 1.0}
    params = [Param("lookback", 20, "Breakout lookback", 2, 300, 1, help="Bars in the rolling high."),
              Param("m_b", 1.0, "Breakout ATR multiple", 0.0, 10.0, 0.1, help="How far above the high, in ATRs, price must close."),
              Param("m_ts", 1.5, "Trailing ATR multiple", 0.1, 10.0, 0.1, help="Exit level = close − m × ATR (adapted to volatility)."),
              Param("s", 1.0, "Volatility sensitivity", 0.0, 5.0, 0.1, help="How strongly the multiples scale with ATR / average ATR.")]

    def generate(self, df, lookback, m_b, m_ts, s):
        a = sma_atr(df, 14)
        v = (a / a.rolling(50, min_periods=1).mean()).fillna(1.0)
        mb = (m_b * (1 + s * (v - 1))).clip(0.3, 5.0)
        # The original included the current bar's own high, so the close could never exceed it (0 trades).
        level = df.high.rolling(lookback, min_periods=1).max().shift(1) + mb * a
        trail = df.close - m_ts * (1 + s * (v - 1)) * a
        above = df.close > level
        return Signals(entry=above & ~above.shift(1, fill_value=False), exit=df.close < trail.shift(1),
                       overlays={"Breakout level": level, "Trailing level": trail})


@register
class PhysicsState(Strategy):
    name = "Physics market state"
    category = "Adaptive"
    source = "Physics_Market_State_VectorBT.py"
    description = ("Treats price like a moving body. Buy when velocity (mean log return) and acceleration are positive, "
                   "price is above its equilibrium (SMA, z-score > 0), short-term volatility exceeds long-term, and the "
                   "entropy of recent up/down moves is low enough. Exit when velocity ≤ 0, acceleration < 0, or the "
                   "z-score ≤ 0.")
    params = [Param("velocity_window", 5, "Velocity window", 2, 100, 1, help="Bars averaged for velocity (mean log return)."),
              Param("acceleration_lag", 3, "Acceleration lag", 1, 50, 1, help="Acceleration = change in velocity over this many bars."),
              Param("equilibrium_window", 20, "Equilibrium window", 5, 300, 1, help="SMA treated as the equilibrium price."),
              Param("short_vol_window", 5, "Short volatility window", 2, 100, 1, help="Short-term volatility lookback."),
              Param("long_vol_window", 20, "Long volatility window", 5, 300, 1, help="Long-term volatility and entropy lookback."),
              Param("max_entropy", 0.95, "Max entry entropy", 0.0, 1.0, 0.01,
                    help="Entropy of down/flat/up moves, normalised 0..1. Lower = more orderly; entries need ≤ this.")]

    def generate(self, df, velocity_window, acceleration_lag, equilibrium_window, short_vol_window, long_vol_window,
                 max_entropy):
        lr = np.log(df.close).diff()
        vel = lr.rolling(velocity_window).mean()
        acc = vel.diff(acceleration_lag)
        sv, lv = lr.rolling(short_vol_window).std(), lr.rolling(long_vol_window).std()
        eq = df.close.rolling(equilibrium_window).mean()
        z = (df.close - eq) / df.close.rolling(equilibrium_window).std(ddof=0).replace(0, np.nan)
        states = np.sign(lr).fillna(0)

        def ent(x):
            p = np.array([(x == -1).mean(), (x == 0).mean(), (x == 1).mean()])
            p = p[p > 0]
            return float(-(p * np.log(p)).sum() / np.log(3))
        entropy = states.rolling(long_vol_window).apply(ent, raw=True)
        entry = (vel > 0) & (acc > 0) & (z > 0) & (sv > lv) & (entropy <= max_entropy)
        exit_ = (vel <= 0) | (acc < 0) | (z <= 0)
        return Signals(entry=entry.fillna(False), exit=exit_.fillna(False), overlays={"Equilibrium": eq},
                       panels={"State": {"Displacement z": z, "Entropy": entropy}}, levels={"State": [0.0, max_entropy]})


@register
class BuyAfterDownDay(Strategy):
    name = "Buy after down bars"
    category = "Patterns"
    source = "buy_after_down_day.py"
    description = ("After N consecutive down bars (close < open), hold for the next bar. The original held close-to-"
                   "close; here the buy fills at the next open and the position is held while the streak condition "
                   "keeps firing.")
    params = [Param("down_bars", 1, "Consecutive down bars", 1, 10, 1, help="How many down bars in a row trigger a buy.")]

    def generate(self, df, down_bars):
        down = df.close < df.open
        streak = down.groupby((down != down.shift()).cumsum()).cumcount() + 1
        streak = streak.where(down, 0)
        trig = streak >= down_bars
        return Signals(entry=trig, exit=~trig)
