"""LSTM high/low strategy imported from Summer23QuantProduct."""
import numpy as np
import pandas as pd

import lstm_model as L
from strategies.base import Param, Signals, Strategy, register

AUTO = "Auto (model for this symbol)"
RULES = ("potential_profit", "entry_tolerance_pct", "buy_stop_loss", "sell_stop_loss", "max_hold_bars")


class LSTMHighLow(Strategy):
    trainable = True
    test_params = {"model": "SPY (percent)", "use_tuned": False, "only_new": False, "potential_profit": 0.001}
    name = "LSTM high/low"
    category = "Machine learning"
    source = "Old LTSM/Summer23QuantProduct (common/model.py, features.py, strategy.py and saved models); percent models are new"
    description = (
        "Once a day, after the 9:30-10:30 bar, a trained neural network (LSTM) predicts the highest and lowest price of "
        "about the next day. If the gap between them is big enough, it buys when price is near the predicted low, or "
        "shorts when price is near the predicted high, at most once a day. It gets out on a trailing stop or after a "
        "time limit. It decides on hourly bars, which it builds from your chart, so use a 5, 15 or 30 minute chart.")
    native_short = True
    default_direction = "both"
    default_exits = {"sizing": "percent_equity", "percent_equity": 75.0}     # $7,500 of $10,000 in the original
    intraday_only = True
    _rule_params = [
        Param("potential_profit", 0.0489, "Smallest predicted gap", 0.0, 0.5, 0.001,
              help="Only trade if (predicted high - predicted low) / predicted low is at least this. 0.05 means 5%."),
        Param("entry_tolerance_pct", 2.9338, "Entry distance %", 0.05, 20.0, 0.1,
              help="How close, in %, price must be to the predicted low (to buy) or the predicted high (to short)."),
        Param("buy_stop_loss", 0.9419, "Long stop multiplier", 0.5, 0.999, 0.005,
              help="Long trailing stop = best close x this. 0.95 means a stop 5% below. It never moves down."),
        Param("sell_stop_loss", 1.0105, "Short stop multiplier", 1.001, 2.0, 0.005,
              help="Short trailing stop = best close x this. 1.05 means a stop 5% above. It never moves up."),
        Param("max_hold_bars", 275, "Longest hold (hours)", 1, 2000, 1,
              help="Get out after this many hourly bars. There are 7 per trading day."),
    ]
    presets = {"Auto: this symbol's model and tuned rules": {"model": AUTO, "use_tuned": True, "only_new": True},
               "Original untuned rules": {"use_tuned": False, "potential_profit": 0.025, "entry_tolerance_pct": 1.5,
                                          "buy_stop_loss": 0.965, "sell_stop_loss": 1.045, "max_hold_bars": 120}}

    @property
    def params(self):                            # rebuilt each time, so newly trained models appear without a restart
        return [
            Param("model", AUTO, "Trained model", choices=[AUTO] + L.available(),
                  help="Auto uses the model trained on the symbol you picked. Make one for any symbol in the Train tab. "
                       "(percent) models work at any price; (old) ones predict exact prices and are out of date."),
            Param("use_tuned", True, "Use the model's tuned rules",
                  help="On: use the trading rules found in training and ignore the five rule inputs below. "
                       "Off: use the inputs below."),
            Param("only_new", True, "Only trade dates the model has never seen",
                  help="On: a fair backtest. Trading starts after the dates used for training and tuning. Off: also "
                       "trades on those dates, which looks better than real life. Live trading always uses On."),
            *self._rule_params]

    def resolve(self, p, symbol="", live=False):
        p = dict(p)
        if p["model"] == AUTO:
            p["model"] = L.name_for(symbol) or AUTO
        if p["model"] != AUTO and p["use_tuned"]:
            p.update({k: v for k, v in L.meta(p["model"])["params"].items() if k in RULES})
        if live:
            p["only_new"] = True
        return p

    def version(self, p):
        return L.version(p["model"]) if p["model"] in L.available() else ""

    def status(self, p, symbol=""):
        if p["model"] == AUTO:
            return f"No model for {symbol} yet. Open the Train tab to make one."
        return (f"Using {p['model']}. Rules: gap at least {p['potential_profit']:.2%}, entry within "
                f"{p['entry_tolerance_pct']:g}%, long stop {1 - p['buy_stop_loss']:.1%}, short stop "
                f"{p['sell_stop_loss'] - 1:.1%}, hold up to {p['max_hold_bars']} hours.")

    def live_start(self, p):
        """Always the same date for a model, so a restart rebuilds the same position."""
        if p["model"] == AUTO:
            return None
        return pd.Timestamp(L.meta(p["model"])["tune_end"], tz="America/New_York") - pd.Timedelta(days=150)

    def live_block(self, p, symbol=""):
        if L.missing_packages():
            return "This strategy needs: pip install " + " ".join(L.missing_packages())
        if p["model"] == AUTO:
            return f"There is no LSTM model for {symbol} yet. Train one in the Train tab first."
        if L.meta(p["model"])["symbol"] != symbol:
            return f"The {p['model']} model can't trade {symbol} live. Set 'Trained model' to Auto."
        return ""

    def warmup(self, p):
        return 1                                 # the model itself waits for enough hourly bars

    def notes(self, df, p, symbol="", feed="", demo=False, direction="both"):
        out = []
        if p["model"] == AUTO:
            return [f"There is no LSTM model for {symbol} yet, so nothing is traded. Train one in the Train tab."]
        if L.missing_packages():
            return ["This strategy needs: pip install " + " ".join(L.missing_packages())]
        m = L.meta(p["model"])
        if L.hourly_bars(df) is None:
            out.append("This chart can't be split into hours starting at 9:30, so the LSTM will not trade. "
                       "Use a 5, 15 or 30 minute chart.")
        if demo:
            out.append("Demo prices are random, so the LSTM's predictions mean nothing here.")
        elif symbol != m["symbol"]:
            out.append(f"The {m['symbol']} model was trained on {m['symbol']} only. Its predictions for {symbol} mean nothing.")
        r = m.get("results", {})
        if "test" in r:
            t = r["test"]
            out.append(f"Test on new data after {m['tune_end']}: the tuned rules made {t['return_pct']:+.1f}% in {t['trades']} "
                       f"trades, against {r['test_buy_hold_pct']:+.1f}% for just holding {m['symbol']}. "
                       + ("Don't trade it with real money." if t["return_pct"] <= 0 else "One test is not proof."))
        if not demo:
            top, last = m.get("train_high_range", [0, np.inf])[1], float(df.close.iloc[-1])
            if last > top:
                out.append(f"Price ({last:,.2f}) is above anything this model saw in training (highest {top:,.2f}), so it "
                           "can't predict it well. It will rarely trade. Retrain it on newer data.")
            first = df.index[0].date()
            early = pd.Timestamp(m["tune_end"]) - pd.Timedelta(days=150)
            if p["only_new"] and str(df.index[-1].date()) <= m["tune_end"]:
                out.append(f"This chart ends before the model's unseen dates begin (after {m['tune_end']}), so there are "
                           "no trades. Pick a later end date.")
            elif p["only_new"]:
                out.append(f"Trades start after {m['tune_end']}. 'Buy & hold' and CAGR below cover the whole chart instead.")
                if first > early.date():
                    out.append(f"To backtest all of the model's unseen dates, set From to {early.date()} or earlier. "
                               "The model needs about 2 months of bars before its first trade.")
            elif str(first) <= m["tune_end"]:
                out.append(f"Results up to {m['train_end']} use data the model was trained on, and up to {m['tune_end']} "
                           "data its rules were tuned on. They look better than real life. Only later dates are a fair test.")
        if direction != "both":
            out.append("The rules trade both long and short. With one side off, the trades it would have taken on the "
                       "other side still use up its one trade at a time.")
        return out

    def live_notes(self):
        return ["The LSTM can hold for days. Its stop only works while this page is open and running; there is no stop "
                "order at Interactive Brokers. After any restart, turn on 'Sync position on start' so an existing position is managed. "
                "Sync also closes a position in this symbol that you opened yourself if the strategy is flat.",
                "Live history always starts at the same date for each model, so 'Bars of history' is ignored."]

    def generate(self, df, model, use_tuned, only_new, potential_profit, entry_tolerance_pct, buy_stop_loss,
                 sell_stop_loss, max_hold_bars):
        n = len(df)
        names = ("le", "lx", "se", "sx")
        a = {k: np.zeros(n, bool) for k in names}
        hi_line, lo_line, stop_line = (np.full(n, np.nan) for _ in range(3))
        built = L.hourly_bars(df) if model in L.available() and not L.missing_packages() else None
        if built is not None:
            h, known = built
            preds = L.predict(model, h)
            close, days = h.close.to_numpy(), h.index.normalize()
            p = dict(potential_profit=potential_profit, entry_tolerance_pct=entry_tolerance_pct,
                     buy_stop_loss=buy_stop_loss, sell_stop_loss=sell_stop_loss, max_hold_bars=max_hold_bars)
            if only_new:                         # start flat on the first day after tuning
                preds = {i: v for i, v in preds.items() if str(days[i].date()) > L.meta(model)["tune_end"]}
            position, stops, highs, lows = L.rules(close, days, preds, p)
            shown = 0                            # position as of the previous chart bar
            for i, pos in enumerate(position):
                k = known[i]
                hi_line[k], lo_line[k], stop_line[k] = highs[i], lows[i], stops[i]
                if i + 1 < len(known) and known[i + 1] == k:
                    continue                     # another hour becomes known on this same chart bar
                if pos != shown:
                    a["lx"][k] |= shown > 0
                    a["sx"][k] |= shown < 0
                    a["le"][k] |= pos > 0
                    a["se"][k] |= pos < 0
                    shown = pos

        def s(x):
            return pd.Series(x, index=df.index)
        return Signals(entry=s(a["le"]), exit=s(a["lx"]), short_entry=s(a["se"]), short_exit=s(a["sx"]),
                       overlays={"LSTM predicted high": s(hi_line).ffill(), "LSTM predicted low": s(lo_line).ffill(),
                                 "LSTM trailing stop": s(stop_line)})


register(LSTMHighLow)
