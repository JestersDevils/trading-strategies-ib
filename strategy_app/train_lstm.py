"""Train a percent-change LSTM for any stock, tune its trading rules, and test both on unseen data.

    python strategy_app/train_lstm.py AAPL MSFT BRK.B               (one or more symbols; also the app's Train tab)
    python strategy_app/train_lstm.py NVDA --csv path/to/bars.csv     (date,open,high,low,close,volume; New York time)
    python strategy_app/train_lstm.py NVDA                            (downloads 30-minute bars from Interactive Brokers)

Oldest 80% trains the network, next 10% picks its stopping point and tunes the rules, newest 10% is only scored.
"""
import argparse
import copy
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lstm_model as L  # noqa: E402

MIN_HOURS = 3500                                 # about 2 years of regular trading hours
COST = 0.0001                                    # 1 bp per side, the app's default slippage
DEFAULT_RULES = {"sell_stop_loss": 1.045, "buy_stop_loss": 0.965, "potential_profit": 0.025,
                 "entry_tolerance_pct": 1.5, "max_hold_bars": 120}


def load(symbol, csv):
    if csv:
        df = pd.read_csv(csv, parse_dates=["date"], index_col="date").sort_index().tz_localize("America/New_York")
    else:
        import data
        import settings
        import store
        conn = settings.connection()                  # the app's Train tab passes its own via IB_* variables
        if "IB_CLIENT_ID" not in os.environ:
            conn["client_id"] += 1                      # don't take over the app's connection
        print(f"{symbol}: downloading 30-minute bars from Interactive Brokers...", flush=True)
        end = datetime.now(timezone.utc)
        df = store.get_bars(data.connect(**conn), symbol, "30 Min",
                            datetime(2016, 1, 1, tzinfo=timezone.utc), end, data.FEED, True)
        if df.empty:
            raise ValueError("Interactive Brokers has no bars for this symbol")
        df = data.drop_incomplete_last_bar(df, "30 Min", end)
    built = L.hourly_bars(df)
    if built is None:
        raise ValueError("these bars can't be split into hours starting at 9:30")
    h = built[0]
    if len(h) < MIN_HOURS:
        raise ValueError(f"only {len(h):,} hours of history; at least {MIN_HOURS:,} (about 2 years) are needed")
    return h


def targets(h, vol):
    """Highest high and lowest low of the next HORIZON hours, as a move from the close, in units of vol."""
    hi = h.high[::-1].rolling(L.HORIZON).max()[::-1].shift(-1)
    lo = h.low[::-1].rolling(L.HORIZON).min()[::-1].shift(-1)
    return np.column_stack([(hi / h.close - 1) / vol, (lo / h.close - 1) / vol])


def pnl(h, position):
    """Trade returns: decided at a close, filled at the next open. Anything still open is closed at the end."""
    o, out, cur, entry = h.open.to_numpy(), [], 0, 0.0
    n = len(h)
    for i in range(n - 1):
        want = position[i] if i < n - 2 else 0
        if want != cur:
            if cur:
                out.append(cur * (o[i + 1] / entry - 1) - 2 * COST)
            cur, entry = want, o[i + 1]
    return np.array(out)


def summary(r):
    return {"trades": int(len(r)), "return_pct": round(float((np.prod(1 + r) - 1) * 100), 1) if len(r) else 0.0,
            "win_rate_pct": round(float((r > 0).mean() * 100), 1) if len(r) else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbols", nargs="+")
    ap.add_argument("--csv", help="use this file instead of Interactive Brokers (one symbol only)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--tries", type=int, default=1500)
    ap.add_argument("--out", default=str(L.MODEL_DIR))
    a = ap.parse_args()
    symbols = list(dict.fromkeys(s.upper() for s in a.symbols))
    if a.csv and len(symbols) > 1:
        ap.error("--csv works with one symbol")
    failed = 0
    for sym in symbols:
        try:
            if not L.valid_symbol(sym):
                raise ValueError("not a valid symbol")
            with tempfile.TemporaryDirectory() as tmp:   # the old model stays in place until the new one is complete
                train(sym, a, Path(tmp))
                out = Path(a.out)
                out.mkdir(parents=True, exist_ok=True)
                for ext in (".pt", ".json"):
                    shutil.copyfile(Path(tmp) / f"{sym}_pct60{ext}", out / f"{sym}_pct60{ext}.part")
                for ext in (".pt", ".json"):
                    os.replace(out / f"{sym}_pct60{ext}.part", out / f"{sym}_pct60{ext}")
            print(f"{sym}: DONE\n", flush=True)
        except Exception as e:                           # carry on with the next symbol
            failed += 1
            print(f"{sym}: FAILED, {type(e).__name__}: {str(e)[:300]}\n", flush=True)
    return 1 if failed else 0


def train(sym, a, out):
    import torch
    h = load(sym, a.csv)
    x, vol = L.pct_features(h)
    y = targets(h, vol)
    ok, has_y, look = ~np.isnan(x).any(axis=1), ~np.isnan(y).any(axis=1), L.LOOKBACK
    rows = np.array([i for i in range(look - 1, len(h)) if ok[i + 1 - look:i + 1].all()])
    first = rows[0]
    def day_start(frac):                         # segments begin at the start of a trading day
        i = first + int((len(h) - first) * frac)
        while h.index[i].date() == h.index[i - 1].date():
            i += 1
        return i
    b1, b2 = day_start(.8), day_start(.9)

    def pick(lo, hi):                            # the target must end inside the same segment
        return rows[(rows >= lo) & (rows + L.HORIZON < hi) & has_y[rows]]
    tr, va, te = pick(0, b1), pick(b1, b2), pick(b2, len(h))
    mean, std = x[tr].mean(0), x[tr].std(0) + 1e-9
    z = np.clip((x - mean) / std, -6, 6).astype(np.float32)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{sym}: {len(h):,} hours on {dev}; train {len(tr):,} | tune {len(va):,} | test {len(te):,} "
          f"(test starts {h.index[b2]:%Y-%m-%d})", flush=True)

    def windows(ix):
        return (torch.tensor(np.stack([z[i + 1 - look:i + 1] for i in ix])).to(dev),
                torch.tensor(y[ix], dtype=torch.float32).to(dev))
    (xt, yt), (xv, yv), (xs, _) = windows(tr), windows(va), windows(te)
    cfg = {"lookback": look, "n_features": x.shape[1], "units": [64, 32], "horizon": L.HORIZON}
    best, best_val, best_seed, vals = None, np.inf, 0, []
    for seed in range(a.seeds):
        torch.manual_seed(seed)
        net = L.build({"config": cfg}).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        wait, seed_best = 0, np.inf
        for _ in range(a.epochs):
            net.train()
            for ix in torch.randperm(len(xt)).split(256):
                opt.zero_grad()
                (net(xt[ix]) - yt[ix]).abs().mean().backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.inference_mode():
                v = (net(xv) - yv).abs().mean().item()
            if v < seed_best:
                seed_best, wait = v, 0
                if v < best_val:
                    best_val, best_seed, best = v, seed, copy.deepcopy(net.state_dict())
            else:
                wait += 1
                if wait >= 8:
                    break
        vals.append(round(seed_best, 4))
        print(f"{sym}: training run {seed + 1} of {a.seeds} finished", flush=True)
    net.load_state_dict(best)
    with torch.inference_mode():
        pred = net.eval()(xs).cpu().numpy()
    # baseline without AI: always the training set's median move, scaled by recent volatility
    base, vt = np.median(y[tr], axis=0), vol[te, None] * 100
    err, berr = (np.abs(pred - y[te]) * vt).mean(0), (np.abs(base - y[te]) * vt).mean(0)
    corr = [float(np.corrcoef(pred[:, j], y[te][:, j])[0, 1]) for j in (0, 1)]
    print("tuning-period error per run", vals, "| baseline", round(float(np.abs(base - y[va]).mean()), 4), "| kept", best_seed)
    print(f"test error, % of price: LSTM high {err[0]:.3f} low {err[1]:.3f} | baseline high {berr[0]:.3f} low {berr[1]:.3f} "
          f"| correlation {corr[0]:.2f} {corr[1]:.2f}", flush=True)

    L.MODEL_DIR = out
    info = {"symbol": sym, "data_min": mean.tolist(), "data_range": std.tolist(), "params": DEFAULT_RULES,
            "train_end": str(h.index[b1 - 1].date()), "tune_end": str(h.index[b2 - 1].date()),
            "data_end": str(h.index[-1].date()), "trained_on": datetime.now().strftime("%Y-%m-%d %H:%M")}
    js = out / f"{sym}_pct60.json"
    torch.save({"state_dict": {k: t.cpu() for k, t in best.items()}, "config": cfg}, js.with_suffix(".pt"))
    js.write_text(json.dumps(info), encoding="utf-8")
    preds = L.predict(f"{sym} (percent)", h)
    close, days = h.close.to_numpy(), h.index.normalize()

    def run(p, lo, hi, pr=preds):                # each segment starts flat
        sub = {i - lo: v for i, v in pr.items() if lo <= i < hi}
        return pnl(h.iloc[lo:hi], L.rules(close[lo:hi], days[lo:hi], sub, p)[0])
    gaps = np.array([(u - d) / d for i, (u, d) in preds.items() if b1 <= i < b2])
    rng, tried = np.random.default_rng(0), []
    for _ in range(a.tries):
        tried.append({"potential_profit": round(float(np.quantile(gaps, rng.uniform(0, .8))), 4),
                      "entry_tolerance_pct": round(float(np.median(gaps) * 100 * rng.uniform(.02, .5)), 3),
                      "buy_stop_loss": round(1 - float(rng.uniform(.005, .1)), 4),
                      "sell_stop_loss": round(1 + float(rng.uniform(.005, .1)), 4),
                      "max_hold_bars": int(rng.integers(3, 140))})

    def tune(pr):
        scored = []
        for p in tried:
            r = run(p, b1, b2, pr)
            if len(r) >= 15:                     # ignore settings that barely traded
                scored.append((float(r.mean() / (r.std() + 1e-9) * np.sqrt(len(r))), p))
        return sorted(scored, key=lambda t: -t[0])
    print(f"{sym}: tuning the trading rules...", flush=True)
    scored = tune(preds)
    res = {"mae_pct": err.round(3).tolist(), "baseline_mae_pct": berr.round(3).tolist(), "corr": np.round(corr, 2).tolist()}
    if scored:
        info["params"] = p = scored[0][1]
        top = [(np.prod(1 + run(q, b2, len(h))) - 1) * 100 for _, q in scored[:50]]
        res.update(tune=summary(run(p, b1, b2)), test=summary(run(p, b2, len(h))),
                   top50_test_median_pct=round(float(np.median(top)), 1))
    # the same rules and tuning, fed by the no-AI baseline instead of the LSTM
    bpred = {i: (close[i] * (1 + base[0] * vol[i]), close[i] * (1 + base[1] * vol[i])) for i in preds}
    bs = tune(bpred)
    if bs:
        res["baseline_test"] = summary(run(bs[0][1], b2, len(h), bpred))
    res["test_buy_hold_pct"] = round(float((close[-1] / close[b2] - 1) * 100), 1)
    info["results"] = res
    js.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("rules", info["params"])
    for label, key in (("tuning period", "tune"), ("NEW DATA", "test"), ("NEW DATA, no-AI guess", "baseline_test")):
        if key in res:
            r = res[key]
            print(f"{label}: {r['return_pct']:+.1f}% in {r['trades']} trades")
    print(f"NEW DATA, just holding: {res['test_buy_hold_pct']:+.1f}%", flush=True)


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)                                  # PyTorch on Python 3.15 can crash while shutting down after training
