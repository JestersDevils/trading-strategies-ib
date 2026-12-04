"""Renko and machine-learning strategies."""
import numpy as np
import pandas as pd

from indicators import atr, dmi, ema, heikin_ashi, htf_apply, renko, rsi, sma, stochastic, supertrend_ex
from strategies.base import Param, Signals, Strategy, register


@register
class RenkoBricks(Strategy):
    name = "Renko bricks"
    category = "Renko"
    source = "renko_brick.py, renko_heikinashi_strategy.py, Renko_HA_Supertrend_Swing_Exit_Experiment.py"
    description = ("Close-based Renko bricks with an ATR brick size, built on the time bars. Buy when an up brick forms, "
                   "with the stop under the brick before it. Exit (or reverse) on a down brick, which needs a two-brick "
                   "move. Optional filters from renko_heikinashi_strategy: daily EMA alignment and a green Heikin-Ashi "
                   "candle.")
    native_short = True
    default_exits = {"stop": "strategy"}
    params = [Param("atr_len", 14, "Brick ATR length", 2, 100, 1, help="Brick size = ATR of this length × multiple, taken when each brick forms."),
              Param("brick_mult", 1.0, "Brick size (× ATR)", 0.1, 10.0, 0.1, help="Bigger bricks = fewer, longer trends."),
              Param("ema_filter", False, "Daily EMA alignment filter",
                    help="Only buy when daily EMA 9 > 21 > 50 (only short when the reverse), using completed days."),
              Param("ha_filter", False, "Heikin-Ashi colour filter", help="Only buy on a green Heikin-Ashi candle (short on red).")]

    def generate(self, df, atr_len, brick_mult, ema_filter, ha_filter):
        b = atr(df, atr_len) * brick_mult
        r = renko(df.close, b)
        new_up = (r.new_bricks > 0) & (r.direction == 1)
        new_dn = (r.new_bricks > 0) & (r.direction == -1)
        bull_ok = bear_ok = pd.Series(True, index=df.index)
        if ema_filter:
            al = htf_apply(df, "1 Day", lambda h: pd.Series(np.where(
                (ema(h.close, 9) > ema(h.close, 21)) & (ema(h.close, 21) > ema(h.close, 50)), 1,
                np.where((ema(h.close, 9) < ema(h.close, 21)) & (ema(h.close, 21) < ema(h.close, 50)), -1, 0)), index=h.index))
            bull_ok, bear_ok = al == 1, al == -1
        if ha_filter:
            ha = heikin_ashi(df)
            bull_ok, bear_ok = bull_ok & (ha.close > ha.open), bear_ok & (ha.close < ha.open)
        return Signals(entry=new_up & bull_ok, exit=new_dn, short_entry=new_dn & bear_ok, short_exit=new_up,
                       long_stop=(r.level - 2 * b).where(r.direction == 1),
                       short_stop=(r.level + 2 * b).where(r.direction == -1),
                       overlays={"Renko level": r.level})


MODELS = ["KNN", "Random forest", "Gradient boosting", "Logistic regression", "Ensemble (vote of RF, GB, LR)"]


def _features(df: pd.DataFrame) -> pd.DataFrame:
    c = df.close
    f = pd.DataFrame(index=df.index)
    for n in (1, 3, 5, 10, 20):
        f[f"ret_{n}"] = c.pct_change(n)
    f["rsi"] = rsi(c, 14) / 100
    macd = ema(c, 12) - ema(c, 26)
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    f["atr_pct"] = atr(df, 14) / c
    f["dist_sma20"] = c / sma(c, 20) - 1
    f["dist_sma50"] = c / sma(c, 50) - 1
    f["stoch_k"] = stochastic(df, 14, 3).k / 100
    f["adx"] = dmi(df, 14).adx / 100
    f["st_dir"] = supertrend_ex(df, 10, 3.0)[1]
    f["range_pct"] = (df.high - df.low) / c
    if "volume" in df and df.volume.gt(0).any():
        v = df.volume.replace(0, np.nan)
        f["vol_z"] = (v - v.rolling(20).mean()) / v.rolling(20).std()
    f = f.replace([np.inf, -np.inf], np.nan)
    # drop features that are mostly missing (e.g. volume z-score when volume is constant)
    return f.loc[:, f.notna().mean() > 0.5]


def _model(kind: str, k: int):
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rf = RandomForestClassifier(n_estimators=60, max_depth=5, min_samples_leaf=5, random_state=0, n_jobs=1)
    gb = GradientBoostingClassifier(n_estimators=60, max_depth=2, learning_rate=0.1, random_state=0)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=0.5))
    if kind == "KNN":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=int(k), weights="distance"))
    if kind == "Random forest":
        return rf
    if kind == "Gradient boosting":
        return gb
    if kind == "Logistic regression":
        return lr
    return VotingClassifier([("rf", rf), ("gb", gb), ("lr", lr)], voting="soft")


@register
class MLClassifier(Strategy):
    name = "ML classifier (walk-forward)"
    category = "Machine learning"
    source = ("KNN_Hour_Min.py, KNN_ST_Hour_Min.py, MACD_KNN.py, ML_Ensemble_15.py, ML_Ensemble_D.py, ensemble_daily.py, "
              "ensemble_intraday.py, stacking_rf_xgb.py, stacking_supertrend_full.py, walkforward_stacked_*.py")
    description = ("Predicts whether price will be higher N bars ahead from indicator features (returns, RSI, MACD, ATR, "
                   "SMA distance, Stochastic, ADX, Supertrend direction, volume). It retrains on a trailing window every "
                   "few bars, using only outcomes already known at that time. Buy when the up-probability is above the "
                   "entry threshold; exit when it falls below the exit threshold. This is one shared re-implementation "
                   "of the ML scripts' approach, not a copy of each one's features or models. XGBoost is replaced by "
                   "scikit-learn gradient boosting.")
    native_short = True
    params = [Param("model", "KNN", "Model", choices=MODELS,
                    help="KNN = k-nearest neighbours (KNN_* scripts). Ensemble = soft vote of random forest, gradient "
                         "boosting and logistic regression (ensemble / stacking scripts)."),
              Param("k", 15, "KNN neighbours", 1, 200, 1, help="Neighbours used by KNN (ignored by other models)."),
              Param("horizon", 5, "Prediction horizon (bars)", 1, 50, 1, help="Label = 1 if the close N bars later is higher."),
              Param("train_bars", 500, "Training window (bars)", 100, 5000, 50, help="How many recent labelled bars each model is trained on."),
              Param("retrain_every", 50, "Retrain every (bars)", 5, 1000, 5,
                    help="Bars between retrains. Smaller adapts faster but is slower to compute."),
              Param("entry_prob", 0.6, "Entry probability", 0.5, 1.0, 0.01, help="Buy when P(up) is at least this (short when P(up) ≤ 1 − this)."),
              Param("exit_prob", 0.5, "Exit probability", 0.0, 1.0, 0.01, help="Exit a long when P(up) drops below this.")]

    def warmup(self, p):
        return int(p["train_bars"]) + int(p["horizon"]) + 60

    def generate(self, df, model, k, horizon, train_bars, retrain_every, entry_prob, exit_prob):
        X = _features(df)
        fwd = df.close.shift(-horizon) / df.close - 1
        y = (fwd > 0).astype(float).where(fwd.notna())
        valid = X.notna().all(axis=1).to_numpy()
        Xv, yv = X.to_numpy(), y.to_numpy()
        n = len(df)
        prob = np.full(n, np.nan)
        start = int(train_bars) + int(horizon) + 50
        for r in range(start, n, int(retrain_every)):
            hi = r - horizon                    # labels of rows < hi are fully known at bar r-1
            lo = max(0, hi - int(train_bars))
            rows = np.arange(lo, hi)
            rows = rows[valid[rows] & ~np.isnan(yv[rows])]
            if len(rows) < 50 or len(np.unique(yv[rows])) < 2:
                continue
            m = _model(model, min(int(k), len(rows) - 1))
            m.fit(Xv[rows], yv[rows].astype(int))
            block = np.arange(r, min(r + int(retrain_every), n))
            block = block[valid[block]]
            if len(block):
                prob[block] = m.predict_proba(Xv[block])[:, 1]
        p = pd.Series(prob, index=df.index)
        return Signals(entry=p >= entry_prob, exit=p < exit_prob, short_entry=p <= 1 - entry_prob,
                       short_exit=p > 1 - exit_prob,
                       panels={"P(up)": {"Probability": p}}, levels={"P(up)": [entry_prob, exit_prob]})
