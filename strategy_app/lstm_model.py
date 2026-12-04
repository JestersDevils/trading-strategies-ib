"""LSTM high/low predictor imported from Summer23QuantProduct (common/model.py, features.py, settings.py).

Each model is two files in strategy_app/models/lstm/ (.pt weights, .json scaler numbers, rules and dates):
  <SYMBOL>_60min   the old price-level models, copied in by import_lstm.py
  <SYMBOL>_pct60   percent-change models, trained by train_lstm.py
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent / "models" / "lstm"
FEATURES = ["open", "high", "low", "close", "volume", "rsi", "upper_band", "middle_band", "lower_band",
            "macdtrade", "stoch"]
# 60-minute profile from the original settings.py
LOOKBACK, BB, RSI, MACD, STOCH = 30, 80, 80, (37, 80, 27), (80, 48, 48)
OPEN_MIN, CLOSE_MIN, HOUR = 9 * 60 + 30, 16 * 60, 60
WARMUP_HOURS = sum(STOCH) + LOOKBACK            # hourly bars before the first possible prediction


HORIZON = 7                                     # hours ahead: about one trading day
VOL_HOURS = 70                                  # two weeks of hours: sets the "normal" size of a move
KINDS = {"percent": "pct60", "old": "60min"}


def available() -> list[str]:
    """Model names such as 'NVDA (percent)'; percent models come first."""
    return [f"{p.stem.rsplit('_', 1)[0]} ({kind})" for kind, tag in KINDS.items()
            for p in sorted(MODEL_DIR.glob(f"*_{tag}.json")) if p.with_suffix(".pt").exists()]


def _stem(name: str) -> str:
    sym, kind = name[:-1].split(" (")
    return f"{sym}_{KINDS[kind]}"


def is_percent(name: str) -> bool:
    return name.endswith("(percent)")


def valid_symbol(symbol: str) -> bool:
    return re.fullmatch(r"[A-Z][A-Z0-9.]{0,9}", symbol) is not None


def name_for(symbol: str) -> str:
    """The percent model trained on this symbol, or an empty string."""
    name = f"{symbol.upper()} (percent)"
    return name if name in available() else ""


def version(name: str) -> str:
    """Changes when the model is retrained."""
    files = [MODEL_DIR / f"{_stem(name)}{ext}" for ext in (".json", ".pt")]
    return "|".join(f"{f}:{f.stat().st_mtime_ns}" for f in files)


def meta(name: str) -> dict:
    return _meta(name, version(name))


@lru_cache(maxsize=16)
def _meta(name, _version):
    return json.loads((MODEL_DIR / f"{_stem(name)}.json").read_text(encoding="utf-8"))


def missing_packages() -> list[str]:
    from importlib.util import find_spec
    return [pip for mod, pip in (("torch", "torch"), ("talib", "TA-Lib")) if find_spec(mod) is None]


def network(symbol: str):
    return _network(symbol, version(symbol))


@lru_cache(maxsize=4)
def _network(symbol, _version):
    import torch
    return build(torch.load(MODEL_DIR / f"{_stem(symbol)}.pt", map_location="cpu", weights_only=True))


def build(blob: dict):
    from torch import nn
    cfg = blob["config"]

    class HLModel(nn.Module):
        """Stacked LSTMs; the last time step gives [high, low]."""

        def __init__(self):
            super().__init__()
            sizes = [cfg["n_features"], *cfg["units"]]
            self.lstms = nn.ModuleList(nn.LSTM(a, b, batch_first=True) for a, b in zip(sizes, sizes[1:]))
            self.head = nn.Linear(sizes[-1], 2)

        def forward(self, x):                   # dropout is only active in training, so it is left out
            for lstm in self.lstms:
                x, _ = lstm(x)
            return self.head(x[:, -1, :])

    net = HLModel()
    if blob.get("state_dict") is not None:
        net.load_state_dict(blob["state_dict"])
    return net.eval()


def hourly_bars(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray] | None:
    """Build the 9:30-aligned hourly bars the model was trained on (7 per day, last one 15:30-16:00).

    Returns (hourly bars, position of the chart bar on which each one is known to be finished),
    or None if this chart cannot be split into 9:30-based hours.
    """
    if len(df) < 3:
        return None
    t = df.index.tz_localize(None) if df.index.tz is not None else df.index
    step = pd.Series(t).diff().min()
    minute = np.asarray(t.hour * 60 + t.minute)
    in_day = (minute >= OPEN_MIN) & (minute < CLOSE_MIN)
    step_min = step.total_seconds() / 60
    aligned = step_min <= HOUR and HOUR % step_min == 0 and np.all((minute[in_day] - OPEN_MIN) % step_min == 0)
    starts_before_open = np.any((minute < OPEN_MIN) & (minute + step_min > OPEN_MIN))
    if not aligned or starts_before_open or not in_day.any():
        return None

    s, day = df[in_day], t[in_day].normalize()
    slot = (minute[in_day] - OPEN_MIN) // HOUR
    label = day + pd.to_timedelta(OPEN_MIN + slot * HOUR, unit="min")
    h = s.groupby(label).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})

    # Every session gets all 7 slots; a slot with no trades is flat at the last close, with zero volume.
    grid = pd.DatetimeIndex([d + pd.Timedelta(minutes=OPEN_MIN + k * HOUR) for d in pd.unique(day) for k in range(7)])
    end = np.minimum(grid + pd.Timedelta(minutes=HOUR), grid.normalize() + pd.Timedelta(minutes=CLOSE_MIN))
    end = pd.DatetimeIndex(end)
    known = np.searchsorted((t + step).to_numpy(), end.to_numpy())   # first chart bar that ends at/after the hour's end
    keep = known < len(df)                                           # drops an hour that is still forming
    h = h.reindex(grid)
    prev = h.close.ffill()
    for col in ("open", "high", "low", "close"):
        h[col] = h[col].fillna(prev)
    h["volume"] = h.volume.fillna(0.0)
    keep &= h.close.notna().to_numpy()
    return h[keep].astype(float), known[keep]


def add_features(h: pd.DataFrame) -> pd.DataFrame:
    import talib
    f = h.copy()
    c, hi, lo = (h[k].to_numpy(float) for k in ("close", "high", "low"))
    f["upper_band"], f["middle_band"], f["lower_band"] = talib.BBANDS(c, timeperiod=BB)
    f["rsi"] = talib.RSI(c, timeperiod=RSI)
    macd, sig, _ = talib.MACD(c, fastperiod=MACD[0], slowperiod=MACD[1], signalperiod=MACD[2])
    k, d = talib.STOCH(hi, lo, c, fastk_period=STOCH[0], slowk_period=STOCH[1], slowd_period=STOCH[2])
    f["macdtrade"], f["stoch"] = macd - sig, k - d
    return f[FEATURES]


def pct_features(h: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(inputs, vol). Everything is a ratio, so it does not matter how high the price is.
    vol = the typical size of a HORIZON-hour move lately; predictions are in units of it."""
    f = add_features(h)
    c, prev = h.close, h.close.shift(1)
    ret = np.log(c / prev)
    vol = ret.rolling(VOL_HOURS).std() * np.sqrt(HORIZON)
    vol = vol.where(vol > 1e-6)
    v = np.log1p(h.volume)
    slot = (h.index.hour * 60 + h.index.minute - OPEN_MIN) // HOUR
    x = pd.DataFrame({
        "ret": ret / vol, "gap": np.log(h.open / prev) / vol, "up": (h.high / c - 1) / vol, "down": (h.low / c - 1) / vol,
        "vol": np.log(vol), "volume": v - v.rolling(VOL_HOURS).mean(), "rsi": f.rsi / 100,
        "bb_up": (f.upper_band / c - 1) / vol, "bb_mid": (f.middle_band / c - 1) / vol,
        "bb_low": (f.lower_band / c - 1) / vol,
        "macd": f.macdtrade / c / vol, "stoch": f.stoch / 100, "slot": slot / 6.0}, index=h.index)
    return x.replace([np.inf, -np.inf], np.nan).to_numpy(float), vol.to_numpy(float)


def rules(close, days, preds, p):
    """The old project's trading rules, hour by hour. Returns (position, stop, target high, target low) arrays."""
    n = len(close)
    out = np.zeros(n, int), np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    pos = held = 0
    stop = t_hi = t_lo = np.nan
    can_enter = False
    for i in range(n):                           # same order as the original: rules first, then the new prediction
        c = close[i]
        if i == 0 or days[i] != days[i - 1]:
            can_enter = False                    # yesterday's unused prediction expires
        if pos == 0:
            if can_enter:
                if abs(c - t_lo) / c * 100 <= p["entry_tolerance_pct"]:
                    pos, stop, held, can_enter = 1, c * p["buy_stop_loss"], 0, False
                elif abs(c - t_hi) / c * 100 <= p["entry_tolerance_pct"]:
                    pos, stop, held, can_enter = -1, c * p["sell_stop_loss"], 0, False
        else:
            held += 1
            if pos > 0:
                stop = max(stop, c * p["buy_stop_loss"])
                hit = c <= stop
            else:
                stop = min(stop, c * p["sell_stop_loss"])
                hit = c >= stop
            if hit or held >= int(p["max_hold_bars"]):
                pos, held = 0, 0
        if i in preds:
            t_hi, t_lo = preds[i]
            if pos == 0:
                can_enter = t_lo > 0 and (t_hi - t_lo) / t_lo >= p["potential_profit"]
        out[0][i], out[1][i], out[2][i], out[3][i] = pos, (stop if pos else np.nan), t_hi, t_lo
    return out


def predict(symbol: str, h: pd.DataFrame) -> dict[int, tuple[float, float]]:
    """{row of the hourly bar: (predicted high, predicted low)}: one per day, after the 9:30-10:30 bar."""
    import torch
    m = meta(symbol)
    pct = is_percent(symbol)
    f, vol = pct_features(h) if pct else (add_features(h).to_numpy(), None)
    first_hour = np.flatnonzero(h.index.hour * 60 + h.index.minute == OPEN_MIN)
    valid = ~np.isnan(f).any(axis=1)
    points = [i for i in first_hour if i + 1 >= LOOKBACK and valid[i + 1 - LOOKBACK:i + 1].all()]
    if not points:
        return {}
    lo, rng = np.array(m["data_min"]), np.array(m["data_range"])
    x = (f - lo) / rng
    if pct:
        x = np.clip(x, -6, 6)
    x = x.astype(np.float32)
    x = np.stack([x[i + 1 - LOOKBACK:i + 1] for i in points])
    out, net = [], network(symbol)
    with torch.inference_mode():
        for i in range(0, len(x), 256):
            out.append(net(torch.from_numpy(x[i:i + 256])).numpy())
    raw = np.concatenate(out)
    if pct:
        ix = np.array(points)
        price = h.close.to_numpy()[ix, None] * (1 + raw * vol[ix, None])
    else:
        price = raw * rng[1:3] + lo[1:3]
    return {i: (float(a), float(b)) for i, (a, b) in zip(points, price)}
