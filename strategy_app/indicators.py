"""Shared indicator functions.

Every function here only uses data up to and including bar t to produce the
value at bar t, so signals built from them can be traded at the next bar's open
without look-ahead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


# --------------------------------------------------------------------------- basics
def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    return pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)


def atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """Wilder ATR (RMA of true range), as used in the Supertrend scripts."""
    return true_range(df).ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


def sma(s: pd.Series, length: int) -> pd.Series:
    return s.rolling(length, min_periods=length).mean()


def ema(s: pd.Series, length: int) -> pd.Series:
    return s.ewm(span=length, adjust=False, min_periods=length).mean()


def wma(s: pd.Series, length: int) -> pd.Series:
    length = max(1, int(length))
    values = s.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    if len(values) >= length:
        weights = np.arange(1, length + 1, dtype=float)
        windows = sliding_window_view(values, length)
        out[length - 1:] = windows @ weights / weights.sum()
    return pd.Series(out, index=s.index)


def rsi(s: pd.Series, length: int = 14) -> pd.Series:
    """Wilder RSI."""
    delta = s.diff()
    gain = delta.clip(lower=0).ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(loss != 0, 100.0).where(gain.notna())


def linreg(s: pd.Series, length: int) -> pd.Series:
    """Pine-style linreg(src, length, 0): least-squares line value at the last bar of each window."""
    n = float(length)
    y = s.astype(float)
    j = pd.Series(np.arange(len(y), dtype=float), index=y.index)
    sum_y = y.rolling(length, min_periods=length).sum()
    sum_jy = (j * y).rolling(length, min_periods=length).sum()
    start = j - (length - 1)
    sum_xy = sum_jy - start * sum_y            # x = 0..n-1 inside each window
    sum_x = n * (n - 1) / 2
    sum_x2 = (n - 1) * n * (2 * n - 1) / 6
    denom = n * sum_x2 - sum_x ** 2
    slope = (n * sum_xy - sum_x * sum_y) / denom if denom else 0.0
    intercept = (sum_y - slope * sum_x) / n
    return intercept + slope * (n - 1)


def crossed_above(a: pd.Series, b) -> pd.Series:
    b_prev = b.shift(1) if isinstance(b, pd.Series) else b
    return ((a > b) & (a.shift(1) <= b_prev)).fillna(False)


def crossed_below(a: pd.Series, b) -> pd.Series:
    b_prev = b.shift(1) if isinstance(b, pd.Series) else b
    return ((a < b) & (a.shift(1) >= b_prev)).fillna(False)


# --------------------------------------------------------------------------- candles
def heikin_ashi(df: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c = (df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
    ha_close = (o + h + l + c) / 4
    ha_open = np.empty_like(ha_close)
    ha_open[0] = (o[0] + c[0]) / 2
    for i in range(1, len(ha_close)):
        ha_open[i] = (ha_open[i - 1] + ha_close[i - 1]) / 2
    ha_high = np.maximum.reduce([h, ha_open, ha_close])
    ha_low = np.minimum.reduce([l, ha_open, ha_close])
    return pd.DataFrame(
        {"open": ha_open, "high": ha_high, "low": ha_low, "close": ha_close}, index=df.index
    )


# --------------------------------------------------------------------------- supertrend
def supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0,
               use_heikin_ashi: bool = False) -> tuple[pd.Series, pd.Series]:
    """Return (line, direction) where direction is +1 (up) / -1 (down)."""
    src = heikin_ashi(df) if use_heikin_ashi else df
    a = atr(df, period).to_numpy()
    hl2 = ((src["high"] + src["low"]) / 2).to_numpy()
    close = src["close"].to_numpy()
    n = len(close)
    upper = hl2 + multiplier * a
    lower = hl2 - multiplier * a
    final_up = np.full(n, np.nan)
    final_lo = np.full(n, np.nan)
    line = np.full(n, np.nan)
    direction = np.zeros(n)
    started = False
    for i in range(n):
        if np.isnan(a[i]):
            continue
        if not started:
            final_up[i], final_lo[i] = upper[i], lower[i]
            direction[i] = 1 if close[i] >= hl2[i] else -1
            started = True
        else:
            final_up[i] = upper[i] if (upper[i] < final_up[i - 1] or close[i - 1] > final_up[i - 1]) else final_up[i - 1]
            final_lo[i] = lower[i] if (lower[i] > final_lo[i - 1] or close[i - 1] < final_lo[i - 1]) else final_lo[i - 1]
            if direction[i - 1] == 1:
                direction[i] = -1 if close[i] < final_lo[i] else 1
            else:
                direction[i] = 1 if close[i] > final_up[i] else -1
        line[i] = final_lo[i] if direction[i] == 1 else final_up[i]
    return pd.Series(line, index=df.index), pd.Series(direction, index=df.index)


# --------------------------------------------------------------------------- hull family
def _half(length: int, divisor: int) -> int:
    return max(1, int(length / divisor))


def _sqrt_len(length: int) -> int:
    return max(1, int(round(np.sqrt(length))))


def hma(s: pd.Series, length: int) -> pd.Series:
    return wma(2.0 * wma(s, _half(length, 2)) - wma(s, length), _sqrt_len(length))


def ehma(s: pd.Series, length: int) -> pd.Series:
    half = _half(length, 2)
    raw = 2.0 * s.ewm(span=half, adjust=False, min_periods=half).mean() - s.ewm(
        span=length, adjust=False, min_periods=length).mean()
    sq = _sqrt_len(length)
    return raw.ewm(span=sq, adjust=False, min_periods=sq).mean()


def thma(s: pd.Series, length: int) -> pd.Series:
    return wma(3.0 * wma(s, _half(length, 3)) - wma(s, _half(length, 2)) - wma(s, length), length)


def hull(s: pd.Series, variation: str, length: int) -> pd.Series:
    if variation == "Hma":
        return hma(s, length)
    if variation == "Ehma":
        return ehma(s, length)
    if variation == "Thma":
        return thma(s, _half(length, 2))
    raise ValueError(f"Unsupported Hull variation: {variation}")


# --------------------------------------------------------------------------- VIDYA
def cmo(s: pd.Series, length: int) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).rolling(length, min_periods=length).sum()
    dn = (-d.clip(upper=0)).rolling(length, min_periods=length).sum()
    return 100 * (up - dn) / (up + dn).replace(0, np.nan)


def vidya(s: pd.Series, length: int = 10, momentum: int = 20, smooth: int = 15) -> pd.Series:
    abs_cmo = cmo(s, momentum).abs().to_numpy()
    x = s.to_numpy(dtype=float)
    alpha = 2.0 / (length + 1)
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        if np.isnan(abs_cmo[i]):
            out[i] = out[i - 1]
        else:
            k = alpha * abs_cmo[i] / 100.0
            out[i] = k * x[i] + (1 - k) * out[i - 1]
    return pd.Series(out, index=s.index).rolling(smooth, min_periods=smooth).mean()


# --------------------------------------------------------------------------- ZigZag
def zigzag_confirmed(close: pd.Series, threshold: pd.Series) -> pd.DataFrame:
    """Non-repainting close-based ZigZag.

    A swing high is confirmed on the bar where the close has fallen `threshold`
    below the running high, and a swing low once it rises `threshold` above the
    running low. Columns returned (all known at bar t):
      last_high / last_low   - most recent confirmed swing high / low price
      high_confirmed / low_confirmed - True on the bar a pivot gets confirmed
      high_pivot_bar / low_pivot_bar - index position where that pivot actually was
    """
    c = close.to_numpy(dtype=float)
    d = threshold.to_numpy(dtype=float)
    n = len(c)
    last_high = np.full(n, np.nan)
    last_low = np.full(n, np.nan)
    hi_conf = np.zeros(n, dtype=bool)
    lo_conf = np.zeros(n, dtype=bool)
    hi_bar = np.full(n, -1)
    lo_bar = np.full(n, -1)
    if n == 0:
        return pd.DataFrame(index=close.index)
    mode = "high"                     # searching for a high first
    cand, cand_i = c[0], 0
    cur_hi = cur_lo = np.nan
    cur_hi_bar = cur_lo_bar = -1
    for t in range(1, n):
        p, th = c[t], d[t]
        if np.isnan(th):
            th = np.inf
        if mode == "high":
            if p > cand:
                cand, cand_i = p, t
            if cand - p >= th:
                cur_hi, cur_hi_bar, hi_conf[t] = cand, cand_i, True
                mode, cand, cand_i = "low", p, t
        else:
            if p < cand:
                cand, cand_i = p, t
            if p - cand >= th:
                cur_lo, cur_lo_bar, lo_conf[t] = cand, cand_i, True
                mode, cand, cand_i = "high", p, t
        last_high[t], last_low[t] = cur_hi, cur_lo
        hi_bar[t], lo_bar[t] = cur_hi_bar, cur_lo_bar
    return pd.DataFrame({
        "last_high": last_high, "last_low": last_low,
        "high_confirmed": hi_conf, "low_confirmed": lo_conf,
        "high_pivot_bar": hi_bar, "low_pivot_bar": lo_bar,
    }, index=close.index)


# --------------------------------------------------------------------------- higher timeframe
def _naive(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return index.tz_localize(None) if index.tz is not None else index


def prior_daily_rsi(close: pd.Series, length: int) -> pd.Series:
    """RSI of the most recent *completed* trading day, mapped onto every bar."""
    days = _naive(close.index).normalize()
    daily = close.groupby(days).last()
    val = rsi(daily, length).shift(1)
    return pd.Series(val.reindex(days).to_numpy(), index=close.index)


def prior_weekly_rsi(close: pd.Series, length: int) -> pd.Series:
    """RSI of the most recent *completed* week (weeks end Friday), mapped onto every bar."""
    weeks = _naive(close.index).to_period("W-FRI")
    weekly = close.groupby(weeks).last()
    val = rsi(weekly, length).shift(1)
    return pd.Series(val.reindex(weeks).to_numpy(), index=close.index)


# =========================================================================== added for the full port
# --------------------------------------------------------------------------- price sources
def source(df: pd.DataFrame, kind: str = "close") -> pd.Series:
    """close | hl2 | hlc3 | ohlc4 | open | high | low"""
    if kind == "hl2":
        return (df.high + df.low) / 2
    if kind == "hlc3":
        return (df.high + df.low + df.close) / 3
    if kind == "ohlc4":
        return (df.open + df.high + df.low + df.close) / 4
    return df[kind]


def atr_by(df: pd.DataFrame, length: int, method: str = "rma") -> pd.Series:
    """ATR with a choice of smoothing: rma (Wilder), sma, ema, or 'range' (SMA of high-low)."""
    if method == "range":
        return (df.high - df.low).rolling(length, min_periods=length).mean()
    tr = true_range(df)
    if method == "sma":
        return tr.rolling(length, min_periods=length).mean()
    if method == "ema":
        return tr.ewm(span=length, adjust=False, min_periods=length).mean()
    return tr.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


# --------------------------------------------------------------------------- generic supertrend
def supertrend_core(close, basis, atr_values, mult) -> tuple[np.ndarray, np.ndarray]:
    """Supertrend from arrays: close, band centre (e.g. hl2), ATR, multiplier (scalar or array).
    Returns (line, direction) as numpy arrays; direction is +1 up, -1 down, 0 before warmup."""
    close = np.asarray(close, float)
    basis = np.asarray(basis, float)
    a = np.asarray(atr_values, float)
    m = np.broadcast_to(np.asarray(mult, float), close.shape)
    n = len(close)
    up, dn = basis - m * a, basis + m * a
    fu, fd = np.full(n, np.nan), np.full(n, np.nan)
    line, d = np.full(n, np.nan), np.zeros(n)
    started = False
    for i in range(n):
        if np.isnan(a[i]) or np.isnan(basis[i]) or np.isnan(m[i]):
            continue
        if not started:
            fu[i], fd[i] = up[i], dn[i]
            d[i] = 1 if close[i] >= basis[i] else -1
            started = True
        else:
            fu[i] = up[i] if (up[i] > fu[i - 1] or close[i - 1] < fu[i - 1]) else fu[i - 1]
            fd[i] = dn[i] if (dn[i] < fd[i - 1] or close[i - 1] > fd[i - 1]) else fd[i - 1]
            if d[i - 1] == 1:
                d[i] = -1 if close[i] < fu[i] else 1
            else:
                d[i] = 1 if close[i] > fd[i] else -1
        line[i] = fu[i] if d[i] == 1 else fd[i]
    return line, d


def supertrend_ex(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0, use_heikin_ashi: bool = False,
                  src: str = "hl2", atr_method: str = "rma") -> tuple[pd.Series, pd.Series]:
    """Supertrend with a choice of candles, band centre and ATR smoothing."""
    candles = heikin_ashi(df) if use_heikin_ashi else df
    a = atr_by(df, int(period), atr_method).to_numpy()
    line, d = supertrend_core(candles.close, source(candles, src), a, multiplier)
    return pd.Series(line, index=df.index), pd.Series(d, index=df.index)


# --------------------------------------------------------------------------- higher timeframe
HTF_CHOICES = ["1 Hour", "4 Hour", "1 Day", "1 Week", "1 Month"]


def _day_number(t: pd.DatetimeIndex) -> np.ndarray:
    # Independent of the index's time unit (pandas 3 may store microseconds instead of nanoseconds).
    return np.asarray(t.values.astype("datetime64[D]").astype(np.int64))


def _htf_keys(index: pd.DatetimeIndex, tf: str) -> np.ndarray:
    t = _naive(index)
    if tf in ("1 Hour", "4 Hour"):
        mins = np.asarray(t.hour * 60 + t.minute - (9 * 60 + 30))
        size = 60 if tf == "1 Hour" else 240
        day = _day_number(t)
        return day * 1000 + np.floor_divide(mins, size) + 500
    if tf == "1 Day":
        return _day_number(t)
    if tf == "1 Week":
        return np.asarray(t.to_period("W-FRI").asi8)
    if tf == "1 Month":
        return np.asarray(t.to_period("M").asi8)
    raise ValueError(tf)


def htf_ohlc(df: pd.DataFrame, tf: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Aggregate bars into higher-timeframe bars. Returns (htf bars indexed by key, key per base bar)."""
    keys = _htf_keys(df.index, tf)
    g = df.groupby(keys, sort=True)
    htf = pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(), "close": g.close.last()})
    return htf, keys


def htf_apply(df: pd.DataFrame, tf: str, func):
    """Compute `func(htf_bars)` on a higher timeframe and map it back onto the base bars.

    Each base bar receives the value of the most recent COMPLETED higher-timeframe bar,
    so nothing from the still-forming bar leaks in. If the higher timeframe is not actually
    higher (every group holds one bar), the value of the bar itself is used.
    `func` may return a Series or a DataFrame indexed like the htf bars.
    """
    htf, keys = htf_ohlc(df, tf)
    vals = func(htf)
    if len(htf) != len(df):
        vals = vals.shift(1)
    mapped = vals.reindex(keys)
    if isinstance(mapped, pd.DataFrame):
        mapped.index = df.index
        return mapped
    return pd.Series(mapped.to_numpy(), index=df.index)


# --------------------------------------------------------------------------- oscillators
def dmi(df: pd.DataFrame, length: int = 14, adx_smoothing: int | None = None) -> pd.DataFrame:
    """Wilder DMI: +DI, -DI and ADX."""
    adx_smoothing = adx_smoothing or length
    up = df.high.diff()
    down = -df.low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)

    def rma(s, n):
        return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()

    atr_ = rma(true_range(df), length)
    pdi = 100 * rma(plus_dm, length) / atr_
    mdi = 100 * rma(minus_dm, length) / atr_
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return pd.DataFrame({"plus_di": pdi, "minus_di": mdi, "adx": rma(dx, adx_smoothing)})


def stoch_rsi(close: pd.Series, rsi_len: int = 14, stoch_len: int = 14, k: int = 3, d: int = 3) -> pd.DataFrame:
    r = rsi(close, rsi_len)
    lo, hi = r.rolling(stoch_len).min(), r.rolling(stoch_len).max()
    raw = 100 * (r - lo) / (hi - lo).replace(0, np.nan)
    kk = raw.rolling(k).mean()
    return pd.DataFrame({"k": kk, "d": kk.rolling(d).mean()})


def stochastic(df: pd.DataFrame, k: int = 14, d: int = 3) -> pd.DataFrame:
    lo, hi = df.low.rolling(k).min(), df.high.rolling(k).max()
    kk = 100 * (df.close - lo) / (hi - lo).replace(0, np.nan)
    return pd.DataFrame({"k": kk, "d": kk.rolling(d).mean()})


def rsi_sma(close: pd.Series, length: int = 14) -> pd.Series:
    """RSI with simple-average gains/losses (as in several of the original scripts)."""
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(length).mean()
    loss = (-delta.clip(upper=0)).rolling(length).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, np.nan))


def rsi_adaptive_wilder(close: pd.Series, n: int) -> pd.Series:
    """Wilder RSI without min_periods (matches adaptive_rsi_strategy.py)."""
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / (dn + 1e-12))


# --------------------------------------------------------------------------- adaptive averages / filters
def sma_atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """SMA of true range with min_periods=1 (the 'compute_atr' used by the adaptive scripts)."""
    return true_range(df).rolling(length, min_periods=1).mean()


def mcginley(src: pd.Series, length: int) -> pd.Series:
    x = src.to_numpy(float)
    mg = np.empty_like(x)
    mg[0] = x[0]
    for i in range(1, len(x)):
        ratio = x[i] / mg[i - 1] if mg[i - 1] != 0 else 1.0
        mg[i] = mg[i - 1] + (x[i] - mg[i - 1]) / (length * ratio ** 4)
    return pd.Series(mg, index=src.index)


def vema(df: pd.DataFrame, n_base: int = 50, n_min: int = 8, atr_len: int = 14, atr_ma_len: int = 50,
         k: float = 1.5) -> pd.Series:
    """Volatility-adaptive EMA: the period shrinks from n_base toward n_min when ATR rises above its average."""
    a = sma_atr(df, atr_len)
    v = (a / a.rolling(atr_ma_len, min_periods=1).mean()).fillna(1.0)
    w = ((v - 1.0) * k).clip(0, 1)
    n_eff = (n_base * (1 - w) + n_min * w).clip(n_min, n_base)
    alpha = (2.0 / (n_eff + 1.0)).to_numpy()
    p = df.close.to_numpy(float)
    out = np.empty_like(p)
    out[0] = p[0]
    for t in range(1, len(p)):
        out[t] = alpha[t] * p[t] + (1 - alpha[t]) * out[t - 1]
    return pd.Series(out, index=df.index)


def kalman_trend(df: pd.DataFrame, atr_len: int = 14, atr_ma_len: int = 50, q_level: float = 1e-4,
                 q_vel: float = 1e-6, r_window: int = 100) -> pd.DataFrame:
    """Constant-velocity Kalman filter on close (kalman_strategy.py). Noise adapts to ATR / avg ATR.
    The measurement noise uses a trailing variance of price changes (the original used the whole
    sample, which leaks future data)."""
    p = df.close.to_numpy(float)
    n = len(p)
    a = sma_atr(df, atr_len)
    v = (a / a.rolling(atr_ma_len, min_periods=1).mean()).fillna(1.0).ewm(span=5).mean().clip(0.5, 3.0).to_numpy()
    r0 = df.close.diff().rolling(r_window, min_periods=5).var().to_numpy()
    first = np.nanmax(r0[:1]) if n else 1e-6
    r0 = np.where(np.isnan(r0), np.nan_to_num(first, nan=1e-6), r0)
    r0 = np.clip(r0, 1e-6, None)
    x = np.array([p[0], 0.0]) if n else np.zeros(2)
    P = np.eye(2) * 0.1
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    mu, vel = np.zeros(n), np.zeros(n)
    for t in range(n):
        Q = np.diag([q_level, q_vel]) * v[t]
        R = r0[t] / v[t]
        xp = F @ x
        Pp = F @ P @ F.T + Q
        y = p[t] - xp[0]
        S = Pp[0, 0] + R
        K = Pp[:, 0] / S
        x = xp + K * y
        P = Pp - np.outer(K, Pp[0, :])
        mu[t], vel[t] = x
    return pd.DataFrame({"level": mu, "velocity": vel}, index=df.index)


# --------------------------------------------------------------------------- kernels
def _kernel_weights(kind: str, bw: float, dist: np.ndarray) -> np.ndarray:
    x = dist / bw
    a = np.abs(x)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        k = {
            "Gaussian": lambda: np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi),
            "Laplace": lambda: np.exp(-a) / (2 * bw),
            "Epanechnikov": lambda: np.where(a <= 1, 0.75 * (1 - a ** 2), 0.0),
            "Triangular": lambda: np.where(a <= 1, 1 - a, 0.0),
            "Quartic": lambda: np.where(a <= 1, 15 / 16 * (1 - a ** 2) ** 2, 0.0),
            "Logistic": lambda: 1 / (np.exp(x) + 2 + np.exp(-x)),
            "Log Logistic": lambda: 1 / (1 + a) ** 2,
            "Cosine": lambda: np.where(a <= 1, np.pi / 4 * np.cos(np.pi / 2 * x), 0.0),
            "Cauchy": lambda: 1 / (np.pi * bw * (1 + x ** 2)),
            "Exponential": lambda: np.exp(-a) / bw,
            "Parabolic": lambda: np.where(a <= 1, 1 - x ** 2, 0.0),
            "Power": lambda: np.where(a <= 1, (1 - a ** 3) ** 3, 0.0),
        }[kind]()
    return np.nan_to_num(k)


KERNELS = ["Laplace", "Gaussian", "Epanechnikov", "Triangular", "Quartic", "Logistic", "Log Logistic",
           "Cosine", "Cauchy", "Exponential", "Parabolic", "Power"]


def kernel_regression(s: pd.Series, bandwidth: int, kind: str = "Laplace", deviations: float = 2.0) -> pd.DataFrame:
    """One-sided (past-only) kernel regression over the last `bandwidth` bars (Multi_Kernel_Regression.py).
    Returns columns: value, upper, lower, slope_sign (+1 rising / -1 falling)."""
    bw = int(bandwidth)
    x = s.to_numpy(float)
    n = len(x)
    w = _kernel_weights(kind, float(bw), np.arange(bw - 1, -1, -1, dtype=float))   # oldest .. newest
    val, sd = np.full(n, np.nan), np.full(n, np.nan)
    if n >= bw and w.sum() > 0:
        win = sliding_window_view(x, bw)
        mu = win @ w / w.sum()
        var = ((win - mu[:, None]) ** 2) @ w / w.sum()
        val[bw - 1:], sd[bw - 1:] = mu, np.sqrt(np.maximum(var, 0)) * deviations
    out = pd.DataFrame({"value": val, "upper": val + sd, "lower": val - sd}, index=s.index)
    out["slope_sign"] = np.sign(out.value.diff())
    return out


def kernel_atr(df: pd.DataFrame, bandwidth: int, kind: str = "Gaussian", use_heikin_ashi: bool = True) -> pd.Series:
    """ATR as a kernel-weighted average of true range (Kernel_Smoothed_Supertrend_Original.py)."""
    c = heikin_ashi(df) if use_heikin_ashi else df
    tr = true_range(c).fillna(c.high - c.low)
    bw = int(bandwidth)
    x = tr.to_numpy(float)
    w = _kernel_weights(kind, float(bw), np.arange(bw, -1, -1, dtype=float))
    out = np.full(len(x), np.nan)
    if len(x) > bw and w.sum() > 0:
        out[bw:] = sliding_window_view(x, bw + 1) @ w / w.sum()
    return pd.Series(out, index=df.index)


def nadaraya_watson(close: pd.Series, h: float = 8.0, r: float = 8.0, x0: int = 25, window: int = 300) -> pd.DataFrame:
    """Rational-quadratic Nadaraya-Watson estimate (past-only), plus the 'lag' line using h-2.
    The original sums over all bars since x0; weights beyond `window` bars are negligible, so the sum is truncated."""
    x = close.to_numpy(float)
    n = len(x)
    out1, out2 = np.full(n, np.nan), np.full(n, np.nan)
    win = int(window)
    dist = np.arange(win - 1, -1, -1, dtype=float)
    w1 = (1 + dist ** 2 / (h ** 2 * 2 * r)) ** (-r)
    w2 = (1 + dist ** 2 / (max(h - 2, 0.5) ** 2 * 2 * r)) ** (-r)
    for i in range(int(x0), n):
        lo = max(int(x0), i - win + 1)
        seg = x[lo:i + 1]
        a1, a2 = w1[-len(seg):], w2[-len(seg):]
        out1[i] = seg @ a1 / a1.sum()
        out2[i] = seg @ a2 / a2.sum()
    return pd.DataFrame({"yhat1": out1, "yhat2": out2}, index=close.index)


def kmeans_atr(df: pd.DataFrame, atr_len: int = 10, training: int = 100, highvol: float = 0.75,
               midvol: float = 0.5, lowvol: float = 0.25, iters: int = 20) -> pd.DataFrame:
    """AlgoAlpha 'Machine Learning Adaptive SuperTrend' volatility clustering.
    For each bar, k-means (3 clusters) is run on the trailing `training` ATR values, the current ATR is
    assigned to the nearest centroid, and that centroid replaces ATR in the Supertrend."""
    a = atr(df, atr_len).to_numpy()
    n = len(a)
    assigned, cluster = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(training - 1, n):
        data = a[i - training + 1:i + 1]
        if np.isnan(data).any():
            continue
        lo, hi = data.min(), data.max()
        cent = np.array([lo + (hi - lo) * highvol, lo + (hi - lo) * midvol, lo + (hi - lo) * lowvol])
        for _ in range(iters):
            lab = np.abs(data[:, None] - cent).argmin(axis=1)
            new = np.array([data[lab == k].mean() if (lab == k).any() else cent[k] for k in range(3)])
            if np.allclose(new, cent):
                break
            cent = new
        k = int(np.abs(a[i] - cent).argmin())
        assigned[i], cluster[i] = cent[k], k
    return pd.DataFrame({"atr": assigned, "cluster": cluster}, index=df.index)


# --------------------------------------------------------------------------- UT Bot
def ut_bot(close: pd.Series, atr_values: pd.Series, key: float = 1.0) -> pd.DataFrame:
    """UT Bot ATR trailing stop and crossover signals (LinReg_UT_Bot.py)."""
    src = close.to_numpy(float)
    loss = (key * atr_values).to_numpy(float)
    n = len(src)
    stop = np.full(n, np.nan)
    for i in range(1, n):
        if np.isnan(loss[i]):
            continue
        prev = stop[i - 1] if not np.isnan(stop[i - 1]) else src[i]
        if src[i] > prev and src[i - 1] > prev:
            stop[i] = max(prev, src[i] - loss[i])
        elif src[i] < prev and src[i - 1] < prev:
            stop[i] = min(prev, src[i] + loss[i])
        elif src[i] > prev:
            stop[i] = src[i] - loss[i]
        else:
            stop[i] = src[i] + loss[i]
    st = pd.Series(stop, index=close.index)
    buy = (close > st) & (close.shift(1) <= st.shift(1))
    sell = (close < st) & (close.shift(1) >= st.shift(1))
    return pd.DataFrame({"stop": st, "buy": buy.fillna(False), "sell": sell.fillna(False)})


# --------------------------------------------------------------------------- Renko
def renko(close: pd.Series, brick: pd.Series) -> pd.DataFrame:
    """Close-based Renko bricks on time bars. Brick size is taken from `brick` at the time each brick forms.
    A reversal needs a move of two bricks. Columns: direction (+1/-1 of the latest brick),
    new_bricks (count formed on this bar), level (latest brick close)."""
    c = close.to_numpy(float)
    b = brick.to_numpy(float)
    n = len(c)
    direction, new, level = np.zeros(n), np.zeros(n), np.full(n, np.nan)
    ref, d = np.nan, 0
    for i in range(n):
        if np.isnan(b[i]) or b[i] <= 0:
            continue
        if np.isnan(ref):
            ref = c[i]
            level[i] = ref
            continue
        cnt = 0
        while cnt < 1000:
            if d >= 0 and c[i] >= ref + b[i]:
                ref += b[i]
                d = 1
            elif d <= 0 and c[i] <= ref - b[i]:
                ref -= b[i]
                d = -1
            elif d == 1 and c[i] <= ref - 2 * b[i]:
                ref -= 2 * b[i]
                d = -1
            elif d == -1 and c[i] >= ref + 2 * b[i]:
                ref += 2 * b[i]
                d = 1
            else:
                break
            cnt += 1
        direction[i], new[i], level[i] = d, cnt, ref
    return pd.DataFrame({"direction": direction, "new_bricks": new, "level": level}, index=close.index)


# --------------------------------------------------------------------------- swing pivots (trailing window)
def trailing_pivots(high: pd.Series, low: pd.Series, depth: int = 12, backstep: int = 2) -> pd.DataFrame:
    """Pivot detection that only looks back (Zigzag_Supertrend_Optimizer_New.detect_pivots):
    bar i is a pivot high if its high is the unique max of the last 2*depth+1 bars. Each pivot is
    labelled HH/LH (highs) or HL/LL (lows) against the previous pivot of the same kind."""
    hi, lo = high.to_numpy(float), low.to_numpy(float)
    n, wsize = len(hi), 2 * depth + 1
    label = np.array([None] * n, dtype=object)
    last_label = np.array([None] * n, dtype=object)
    last_h = last_l = np.nan
    skip, cur = -1, None
    for i in range(n):
        if i >= wsize - 1 and i > skip:
            wh, wl = hi[i - wsize + 1:i + 1], lo[i - wsize + 1:i + 1]
            if hi[i] >= wh.max() and (wh == hi[i]).sum() == 1:
                label[i] = "HH" if (np.isnan(last_h) or hi[i] > last_h) else "LH"
                last_h, skip = hi[i], i + backstep
            elif lo[i] <= wl.min() and (wl == lo[i]).sum() == 1:
                label[i] = "LL" if (np.isnan(last_l) or lo[i] < last_l) else "HL"
                last_l, skip = lo[i], i + backstep
        if label[i] is not None:
            cur = label[i]
        last_label[i] = cur
    return pd.DataFrame({"label": label, "last_label": last_label}, index=high.index)


# --------------------------------------------------------------------------- session helpers
def session_info(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Per-bar date, minutes since midnight (New York), and whether it is the first bar of its day."""
    t = _naive(index)
    day = t.normalize()
    first = np.r_[True, np.asarray(day[1:] != day[:-1])] if len(day) else np.array([], bool)
    return pd.DataFrame({"day": day, "minute": np.asarray(t.hour * 60 + t.minute), "first": first}, index=index)


def prior_day_levels(df: pd.DataFrame) -> pd.DataFrame:
    """Previous session's high, low and close mapped onto every bar of the current session."""
    day = _naive(df.index).normalize()
    g = df.groupby(day)
    d = pd.DataFrame({"high": g.high.max(), "low": g.low.min(), "close": g.close.last()}).shift(1)
    m = d.reindex(day)
    m.index = df.index
    return m
