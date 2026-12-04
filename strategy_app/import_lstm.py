"""Copy trained 60-minute LSTM models from a Summer23QuantProduct folder into this app.

    python strategy_app/import_lstm.py "D:/path/to/Summer23QuantProduct"

Run it again after retraining. It only reads from that folder. The scaler files are pickles,
which can run code when opened, so only point this at a folder you trust.
"""
import json
import pickle
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lstm_model as L  # noqa: E402

DEFAULTS = {"sell_stop_loss": 1.045, "buy_stop_loss": 0.965, "potential_profit": 0.025,
            "entry_tolerance_pct": 1.5, "max_hold_bars": 120}


def main(root: Path) -> None:
    L.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for pt in sorted((root / "models").glob("*_HL_60min.pt")):
        sym = pt.name.split("_")[0]
        with open(root / "models" / f"{sym}_scalers_60min.pkl", "rb") as fh:
            sc = pickle.load(fh)
        if sc["columns"] != L.FEATURES:
            raise ValueError(f"{sym}: unexpected feature columns")
        scaler = sc["features"]
        tuned = root / "models" / f"{sym}_strategy_60min.json"
        params = {**DEFAULTS, **(json.loads(tuned.read_text())["params"] if tuned.exists() else {})}
        bars = pd.read_csv(root / "data" / sym / "60min.csv", parse_dates=["date"], index_col="date").sort_index()
        feats = L.add_features(bars).dropna()
        n = len(feats)
        info = {"symbol": sym, "data_min": scaler.data_min_.tolist(), "data_range": scaler.data_range_.tolist(),
                "params": params,
                # the original split: 80% training, 10% rule tuning, 10% untouched test
                "train_end": str(feats.index[int(n * 0.8) - 1].date()),
                "tune_end": str(feats.index[int(n * 0.9) - 1].date()),
                "train_high_range": [float(scaler.data_min_[1]), float(scaler.data_max_[1])]}
        (L.MODEL_DIR / f"{sym}_60min.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        shutil.copyfile(pt, L.MODEL_DIR / f"{sym}_60min.pt")
        print("imported", sym, "| trained to", info["train_end"], "| tuned to", info["tune_end"],
              "| trained on highs", [round(v, 2) for v in info["train_high_range"]])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
