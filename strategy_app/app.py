"""Strategy Lab (Interactive Brokers): pick a strategy and a US equity, pull bars from Interactive Brokers,
backtest, replay bar by bar, and run it live against an IB PAPER account through TWS or IB Gateway.

Run:  streamlit run strategy_app/app.py
"""
from __future__ import annotations

import html
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import combine as cb                                      # noqa: E402
import data as alp                                        # noqa: E402
import live as live_rules                                 # noqa: E402
import profiles                                           # noqa: E402
import store                                              # noqa: E402
import settings as app_settings                           # noqa: E402
from charts import build_figure                           # noqa: E402
from engine import Settings, backtest                     # noqa: E402
from strategies import REGISTRY, Signals                  # noqa: E402

ss = st.session_state
ss.setdefault("live", {"running": False, "last_bar": None, "last_target": None, "desired": None,
                       "log": [], "key": None, "stop_order_id": None})
LIVE_ON = ss.live["running"]
st.set_page_config(page_title="▶ LIVE ON · Strategy Lab" if LIVE_ON else "Strategy Lab",      # browser tab
                   page_icon="🟢" if LIVE_ON else "📈", layout="wide")
st.markdown("""<style>
.st-key-live_start_btn button:disabled {background:#9e9e9e !important; border-color:#9e9e9e !important;
    color:#eeeeee !important; opacity:1 !important; cursor:not-allowed;}
.st-key-live_start_btn button:not(:disabled) {background:#2e7d32 !important; border-color:#2e7d32 !important;
    color:#ffffff !important;}
.st-key-live_stop_btn button:not(:disabled) {background:#d32f2f !important; border-color:#d32f2f !important;
    color:#ffffff !important; font-weight:700;}
.st-key-live_stop_btn button:not(:disabled):hover {background:#b71c1c !important; border-color:#b71c1c !important;}
.live-banner {padding:.7rem 1rem; border-radius:.5rem; color:#fff; font-size:1.1rem; margin-bottom:.5rem;}
.live-banner b {font-size:1.25rem;}
</style>""", unsafe_allow_html=True)

DIRECTIONS = {"long": "Long only", "short": "Short only", "both": "Long & short"}
STOPS = {"none": "None", "strategy": "Strategy's own stop level", "atr": "Fixed ATR stop",
         "atr_trailing": "Trailing ATR stop", "percent": "Fixed % stop"}
TARGETS = {"none": "None", "percent": "Fixed % target", "atr": "ATR-multiple target", "strategy": "Strategy's own target"}


# =========================================================================== helpers
def synthetic_bars(tf: str, start: date, end: date, seed: int = 7) -> pd.DataFrame:
    """Random-walk OHLC so the app can be tried without a connection to Interactive Brokers."""
    if alp.is_intraday(tf):
        mins = int(alp.bar_duration(tf).total_seconds() // 60)
        days = pd.bdate_range(start, end)
        stamps = [d + pd.Timedelta(minutes=9 * 60 + 30 + k) for d in days for k in range(0, 390, mins)]
        idx = pd.DatetimeIndex(stamps).tz_localize(alp.NY)
    else:
        idx = (pd.date_range(start, end, freq="W-MON") if tf == "1 Week" else pd.bdate_range(start, end)).tz_localize(alp.NY)
    rng = np.random.default_rng(seed)
    scale = np.sqrt(alp.bar_duration(tf).total_seconds() / 23400) if alp.is_intraday(tf) else (2.2 if tf == "1 Week" else 1.0)
    rets = rng.normal(0.0004 * scale ** 2, 0.012 * scale, len(idx))
    rets += 0.004 * scale * np.sin(np.arange(len(idx)) / 60)          # some trends to trade
    close = 100 * np.exp(np.cumsum(rets))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.002 * scale, len(idx)))
    wig = np.abs(rng.normal(0, 0.006 * scale, len(idx))) * close
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) + wig,
                         "low": np.minimum(open_, close) - wig, "close": close,
                         "volume": rng.integers(1e5, 1e6, len(idx)).astype(float)}, index=idx)


@st.cache_data(ttl=3600, show_spinner=False, max_entries=32)
def cached_bars(_client, symbol, tf, start, end, feed, regular_hours):
    return store.get_bars(_client, symbol, tf, start, end, feed, regular_hours)


@st.cache_data(show_spinner=False, max_entries=24)
def cached_signals(strategy_name: str, params_items: tuple, df: pd.DataFrame, version: str, _strategy) -> Signals:
    return _strategy.run(df, **dict(params_items))


def slice_signals(sig: Signals, n: int) -> Signals:
    """Signals for the first n bars (valid because every strategy is causal: see tests/test_core.py)."""
    cut = lambda s: None if s is None else s.iloc[:n]
    return Signals(entry=cut(sig.entry), exit=cut(sig.exit), short_entry=cut(sig.short_entry),
                   short_exit=cut(sig.short_exit), entry_stop=cut(sig.entry_stop),
                   short_entry_stop=cut(sig.short_entry_stop), long_stop=cut(sig.long_stop),
                   short_stop=cut(sig.short_stop), long_target=cut(sig.long_target), short_target=cut(sig.short_target),
                   overlays={k: v.iloc[:n] for k, v in sig.overlays.items()},
                   panels={p: {k: v.iloc[:n] for k, v in d.items()} for p, d in sig.panels.items()},
                   levels=sig.levels)


IB = "Interactive Brokers"


def friendly_error(e: Exception) -> str:
    text = str(e)
    low = text.lower()
    if isinstance(e, ConnectionError) or "connect" in low and "refused" in low:
        return text[:400]
    if "354" in text or "162" in text and ("permission" in low or "subscri" in low):
        return f"Interactive Brokers refused the data for your market data subscriptions: {text[:200]}"
    if "200" in text and "security definition" in low or "doesn't know" in low:
        return f"Interactive Brokers doesn't recognise that symbol: {text[:200]}"
    if isinstance(e, TimeoutError) or type(e).__name__ == "TimeoutError":
        return "Interactive Brokers did not answer in time. Is TWS / IB Gateway still logged in?"
    return text[:300]


def ib_conn() -> dict:
    """Connection details from the sidebar."""
    return {"host": str(ss.get("ib_host") or "127.0.0.1").strip(), "port": int(ss.get("ib_port") or 7497),
            "client_id": int(ss.get("ib_client_id") or 17), "account": str(ss.get("ib_account") or "").strip().upper()}


def ib_session():
    return alp.connect(**ib_conn())


def keys_ok() -> bool:
    return bool(ss.get("ib_host")) and bool(ss.get("ib_port"))


def pkey(strategy, pname):
    return f"p::{strategy.name}::{pname}"


def apply_preset(strategy):
    name = ss.get(f"preset::{strategy.name}")
    for k, v in strategy.presets.get(name, {}).items():
        ss[pkey(strategy, k)] = v


def param_widgets(strategy, container) -> dict:
    vals = {}
    for p in strategy.params:
        key = pkey(strategy, p.name)
        label = p.label or p.name
        h = p.help or None
        if p.kind == "choice":
            prof.prep(key, p.default, choices=p.choices)
            vals[p.name] = container.selectbox(label, p.choices, key=key, help=h)
        elif p.kind == "bool":
            prof.prep(key, p.default)
            vals[p.name] = container.checkbox(label, key=key, help=h)
        elif p.kind == "int":
            prof.prep(key, int(p.default), low=int(p.min), high=int(p.max))
            vals[p.name] = int(container.number_input(label, min_value=int(p.min), max_value=int(p.max),
                                                      step=int(p.step or 1), key=key, help=h))
        else:
            step = float(p.step or 0.1)
            fmt = "%.6f" if step < 1e-3 else ("%.3f" if step < 0.01 else None)
            prof.prep(key, float(p.default), low=float(p.min), high=float(p.max))
            ss[key] = float(ss[key])                        # presets may hold ints for float inputs
            vals[p.name] = float(container.number_input(label, min_value=float(p.min), max_value=float(p.max),
                                                        step=step, key=key, help=h, format=fmt))
    return vals


def describe_exits(ex: dict) -> str:
    if not ex:
        return "The strategy's own exit signals only (no extra stop, target or time limit)."
    parts = []
    stop = ex.get("stop")
    if stop == "percent":
        parts.append(f"{ex.get('stop_pct')}% stop")
    elif stop in ("atr", "atr_trailing"):
        parts.append(f"{ex.get('stop_atr_mult', 2.0)}×ATR({ex.get('stop_atr_len', 14)}) "
                     f"{'trailing ' if stop == 'atr_trailing' else ''}stop")
    elif stop == "strategy":
        parts.append("the strategy's own stop level")
    if ex.get("target") == "percent":
        parts.append(f"{ex.get('target_pct')}% target")
    elif ex.get("target") == "atr":
        parts.append(f"{ex.get('target_atr_mult')}×ATR target")
    if ex.get("max_bars"):
        parts.append(f"exit after {ex['max_bars']} bar(s){' at the close' if ex.get('time_exit_at_close') else ''}")
    if ex.get("sizing") == "risk_percent":
        parts.append(f"size to risk {ex.get('risk_percent', 1.0)}% of equity")
    elif ex.get("percent_equity"):
        parts.append(f"{ex['percent_equity']:g}% of equity per trade")
    return "Exit signals plus " + ", ".join(parts) + "."


def fmt_metric(k, v):
    if isinstance(v, str):
        return v
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if k.endswith("$") or k == "Final equity":
        return f"${v:,.0f}"
    if k.endswith("%"):
        return f"{v:,.2f}%"
    if k == "Trades":
        return f"{int(v)}"
    if np.isinf(v):
        return "∞"
    return f"{v:,.2f}"


METRIC_HELP = {
    "Final equity": "Account value at the last bar, including any open position at the last close.",
    "Total return %": "Final equity / starting equity − 1.",
    "CAGR %": "Compound annual growth rate over the backtest period (shown for periods of 30+ days).",
    "Buy & hold %": "Return from simply holding the stock from the end of the warmup to the last bar.",
    "Max drawdown %": "Largest peak-to-trough fall of the equity curve.",
    "Sharpe": "Annualised mean / standard deviation of daily equity returns (risk-free rate 0).",
    "Sortino": "Like Sharpe but only penalises downside volatility.",
    "Avg day %": "Average change in the account per trading day, including days without trades.",
    "Positive days %": "Share of all trading days on which the account rose.",
    "Negative days %": "Share of all trading days on which the account fell. The rest had no change (no trades).",
    "Trades": "Completed round trips (an open position at the end is not counted).",
    "Win rate %": "Share of completed trades with a profit after costs.",
    "Profit factor": "Gross profit / gross loss of completed trades.",
    "Avg win $": "Average profit of winning trades.",
    "Avg loss $": "Average loss of losing trades.",
    "Avg bars held": "Average number of bars between entry and exit.",
    "Long / short trades": "Number of long and short round trips.",
    "Open position": "Side of the position still open at the last bar, if any.",
}


def show_metrics(m: dict):
    items = list(m.items())
    for chunk in range(0, len(items), 7):
        cols = st.columns(7)
        for col, (k, v) in zip(cols, items[chunk:chunk + 7]):
            col.metric(k, fmt_metric(k, v), help=METRIC_HELP.get(k))


def run_strategy(df, strategy, params, settings, sig=None):
    sig = sig if sig is not None else cached_signals(strategy.name, tuple(sorted(params.items())), df,
                                                          strategy.version(params), strategy)
    s = replace(settings, warmup=strategy.warmup(params))
    return sig, backtest(df, sig, s)


# =========================================================================== sidebar
def load_settings_into_session(force: bool = False):
    """Fill the connection and default widgets from strategy_app/settings.toml."""
    when = profiles.stamp(app_settings.PATH)
    cfg = app_settings.load()
    conn = app_settings.connection(cfg)
    fields = (("host", "ib_host"), ("port", "ib_port"), ("client_id", "ib_client_id"), ("account", "ib_account"))
    if not force and "ib_host" in ss and ss.get("toml_stamp") != when:      # the file was edited while the app is running
        if not cfg["error"]:
            old = ss.get("toml_ib", {})
            for name, key in fields:
                if conn[name] != old.get(name):
                    ss[key] = conn[name]
            ss["settings_msg"] = f"Picked up the changes in {app_settings.PATH.name}."
    ss["toml_stamp"] = when
    if not cfg["error"]:
        ss["toml_ib"] = dict(conn)
    ss["settings_error"] = cfg["error"]
    if force or "ib_host" not in ss:
        for name, key in fields:
            ss[key] = conn[name]
        if not force:                                        # each strategy remembers its own symbol and timeframe
            ss["symbol"] = cfg["defaults"]["symbol"].upper() or "SPY"
            ss["tf"] = cfg["defaults"]["timeframe"] if cfg["defaults"]["timeframe"] in alp.TIMEFRAMES else "1 Day"
        ss["source"] = IB
        if force:
            ss["settings_msg"] = f"Reloaded {app_settings.PATH.name}."


def save_session_to_settings():
    path = app_settings.save(ib_conn(), ss.get("symbol", "SPY"), ss.get("tf", "1 Day"))
    ss["toml_stamp"] = profiles.stamp(path)
    ss["settings_msg"] = f"Saved to {path}."


app_settings.ensure_file()
load_settings_into_session()

MARKET_KEYS = ["symbol", "tf", "source", "rth", "end"] + [f"start::{t}" for t in alp.TIMEFRAMES]
picks = profiles.Profile(ss, "picks")                        # which strategy is open
prof = profiles.Profile(ss, "strategy", carry=MARKET_KEYS)   # that strategy's own settings
picks.open("_last_used")

with st.sidebar:
    st.title("📈 Strategy Lab")
    # The strategy is chosen first, because its saved settings fill in everything else. The boxes keep the order on screen.
    top_box = st.container()

    st.subheader("Strategy")
    categories = sorted({s.category for s in REGISTRY.values()})
    picks.prep("category", "Supertrend", choices=categories)
    cat = st.selectbox("Category", categories, key="category",
                       help="Strategies are grouped by family. Every one is a port of one or more scripts in this repo.")
    names = sorted(n for n, s in REGISTRY.items() if s.category == cat)
    picks.prep(f"strategy::{cat}", names[0], choices=names)
    strat_name = st.selectbox("Strategy", names, key=f"strategy::{cat}", help="Pick a strategy in this family.")
    strategy = first = REGISTRY[strat_name]
    first_box = st.container()

    picks.prep("combine", False)
    use_combo = st.checkbox("➕ Combine with a second strategy", key="combine",
                            help="Trade only when both strategies give the same signal.")
    if use_combo:
        st.subheader("Second strategy")
        picks.prep("category2", "RSI & oscillators", choices=categories)
        cat2 = st.selectbox("Second category", categories, key="category2",
                            help="Family of the second strategy.")
        names2 = sorted(n for n, s in REGISTRY.items() if s.category == cat2 and n != first.name)
        if not names2:
            st.warning("The only strategy in this family is already your first one. Pick another family.")
            use_combo = False
    if use_combo:
        picks.prep(f"strategy2::{cat2}::{first.name}", names2[0], choices=names2)
        second = REGISTRY[st.selectbox("Second strategy", names2, key=f"strategy2::{cat2}::{first.name}",
                                       help="The strategy that must agree with the first one.")]
    picks.flush()
    if use_combo:                       # a new pair starts from each strategy's own saved inputs
        prof.flush()
        own = [(s, profiles.read(profiles.path_for(s.name))) for s in (first, second)]
        prof.open(f"{first.name} + {second.name}",
                  {k: v for s, saved in own for k, v in saved.items()
                   if k.startswith(f"p::{s.name}::") or k == f"preset::{s.name}"})
    else:
        prof.open(first.name)

with top_box:
    with st.expander("Interactive Brokers connection", expanded=not ss.get("ib_ok")):
        c1, c2 = st.columns([3, 2])
        c1.text_input("Host", key="ib_host",
                      help="Where TWS or IB Gateway runs. 127.0.0.1 means this computer.")
        c2.number_input("Port", 1, 65535, step=1, key="ib_port",
                        help="Paper trading: 7497 for TWS, 4002 for IB Gateway. Set in TWS under Configure > API > "
                             "Settings > Socket port.")
        c1, c2 = st.columns([2, 3])
        c1.number_input("Client ID", 0, 999, step=1, key="ib_client_id",
                        help="A number no other program uses on the same TWS. Training uses this number + 1.")
        c2.text_input("Paper account", key="ib_account", type="password",
                      help="Your paper account number (starts with DU). Empty = the first account in the login.")
        b1, b2, b3 = st.columns(3)
        b1.button("💾 Save", on_click=save_session_to_settings, width="stretch",
                  help="Write the connection, symbol and timeframe shown here to strategy_app/settings.toml "
                       "(git-ignored, stays on this computer).")
        b2.button("⟳ Reload", on_click=load_settings_into_session, kwargs={"force": True}, width="stretch",
                  help="Re-read strategy_app/settings.toml after you edit it in a text editor.")
        if b3.button("🔌 Test", width="stretch", help="Connect to TWS / IB Gateway and show the account."):
            try:
                sess = ib_session()
                acct = sess.account
                ss["ib_ok"] = True
                ss["settings_msg"] = (f"Connected to {alp.account_summary(sess)['Status']}."
                                      + ("" if alp.is_paper(acct) else " This is NOT a paper account: orders are refused."))
            except Exception as e:
                ss["ib_ok"] = False
                ss["settings_error"] = friendly_error(e)
        if ss.get("settings_error"):
            st.error(ss["settings_error"])
        if ss.get("settings_msg"):
            st.success(ss.pop("settings_msg"))
        st.caption(f"Settings file: `{app_settings.PATH}`. Needs TWS or IB Gateway running and logged in to your "
                   "**paper** account, with the API turned on. Orders are refused on any other account.")

    prof.prep("source", IB, choices=[IB, "Demo (synthetic)"])
    source = st.radio("Data source", [IB, "Demo (synthetic)"], horizontal=True, key="source",
                      help="Interactive Brokers downloads real bars through TWS / IB Gateway. Demo generates a random "
                           "price series so you can try the app without a connection.")

    st.subheader("Market")
    prof.prep("symbol", "SPY")
    symbol = st.text_input("Symbol", key="symbol",
                           help="Any US stock or ETF ticker, e.g. AAPL, MSFT, QQQ.").strip().upper()
    prof.prep("tf", "1 Day", choices=list(alp.TIMEFRAMES))
    tf = st.selectbox("Timeframe", list(alp.TIMEFRAMES), key="tf",
                      help="Bar size. Signals are evaluated when each bar closes.")
    intraday = alp.is_intraday(tf)
    default_days = {"1 Min": 10, "5 Min": 60, "15 Min": 120, "30 Min": 240, "1 Hour": 365,
                    "4 Hour": 730, "1 Day": 365 * 5, "1 Week": 365 * 10}[tf]
    prof.prep(f"start::{tf}", date.today() - timedelta(days=default_days), low=date(1990, 1, 1),
              high=date.today(), auto=True)
    prof.prep("end", date.today(), low=date(1990, 1, 1), high=date.today(), auto=True)
    prof.prep("rth", True)
    c1, c2 = st.columns(2)
    start_d = c1.date_input("From", min_value=date(1990, 1, 1), max_value=date.today(), key=f"start::{tf}",
                            help="First day of history to download. Include enough extra history for the warmup.")
    end_d = c2.date_input("To", min_value=date(1990, 1, 1), max_value=date.today(), key="end",
                          help="Last day of history to download.")
    regular = st.checkbox("Regular hours only (9:30–16:00 ET)", disabled=not intraday, key="rth",
                          help="Drop pre-market and after-hours bars. Intraday timeframes only.")

with first_box:
    st.caption(strategy.description)
    st.caption(f"Ported from: `{strategy.source}`")
    if strategy.intraday_only and not intraday:
        st.warning("This strategy works on intraday bars only. Pick a minute or hour timeframe.")
    if strategy.presets:
        prof.prep(f"preset::{strategy.name}", "(custom)", choices=["(custom)"] + list(strategy.presets))
        st.selectbox("Preset", ["(custom)"] + list(strategy.presets), key=f"preset::{strategy.name}",
                     on_change=apply_preset, args=(strategy,),
                     help="Parameter sets taken from the original scripts. Choosing one fills in the inputs below.")
    raw_params = param_widgets(strategy, st)

with st.sidebar:
    if use_combo:
        st.caption(second.description)
        if second.intraday_only and not intraday:
            st.warning("The second strategy works on intraday bars only. Pick a minute or hour timeframe.")
        if second.presets:
            prof.prep(f"preset::{second.name}", "(custom)", choices=["(custom)"] + list(second.presets))
            st.selectbox("Second preset", ["(custom)"] + list(second.presets), key=f"preset::{second.name}",
                         on_change=apply_preset, args=(second,),
                         help="Ready-made inputs for the second strategy. Choosing one fills in the inputs below.")
        params2 = param_widgets(second, st)
        st.subheader("How they combine")
        prof.prep("combo_mode", cb.MODES[0], choices=cb.MODES)
        mode = st.selectbox("They agree when", cb.MODES, key="combo_mode",
                            help="Same signal close together: both give a buy (or both a short) within a few bars, and "
                                 "neither has exited since. Both in the same position: each strategy, run alone with its "
                                 "own stops, would be holding the same side, however long ago it got in.")
        prof.prep("combo_window", 5, low=0, high=100)
        window = st.number_input("Bars apart at most", 0, 100, step=1, key="combo_window", disabled=mode != cb.SIGNALS,
                                 help="How far apart the two signals may be. 0 means on the same bar, which is rare.")
        prof.prep("combo_exit", cb.EXITS[0], choices=cb.EXITS)
        exit_when = st.selectbox("Get out", cb.EXITS, key="combo_exit",
                                 help="Which exit signal closes the trade. A signal to trade the other way counts as an "
                                      "exit. With 'both' in signal mode, the two exits must also be close together.")
        prof.prep("combo_stops", cb.STOPS_FROM[0], choices=cb.STOPS_FROM)
        stops_from = st.selectbox("Stops, targets and sizing from", cb.STOPS_FROM, key="combo_stops",
                                  help="Whose own exit rules also protect the trade. Used when 'Use the strategy's exit "
                                       "rules' is on.")
        strategy = cb.Combined(first, second)
        strat_name = strategy.name
        raw_params = {"a": raw_params, "b": params2, "mode": mode, "window": int(window), "exit_when": exit_when,
                      "stops_from": stops_from}
    params = strategy.resolve(raw_params, symbol)
    live_params = strategy.resolve(raw_params, symbol, live=True)
    if strategy.status(params, symbol):
        st.caption(strategy.status(params, symbol))

    st.subheader("Trading")
    dirs = list(DIRECTIONS)
    prof.prep(f"dir::{strategy.name}", strategy.default_direction, choices=dirs)
    direction = st.selectbox("Direction", dirs,
                             format_func=DIRECTIONS.get, key=f"dir::{strategy.name}",
                             help=("Long only: buy and sell. Short only: sell short and buy to cover. Long & short: "
                                   "reverse between the two. " +
                                   ("This strategy has its own short rules." if strategy.native_short else
                                    "This strategy has no short rules of its own, so a short is opened on its exit "
                                    "signal and covered on its entry signal.")))
    prof.prep(f"sx::{strategy.name}", True)
    use_strat_exits = st.checkbox("Use the strategy's exit rules", key=f"sx::{strategy.name}",
                                  help="On: use the stops / targets / time exits from the original script. "
                                       "Off: set your own under Risk & exits.")
    strat_exits = strategy.exits(params)
    if use_strat_exits:
        st.caption(describe_exits(strat_exits))

    with st.expander("Risk & exits", expanded=not use_strat_exits):
        prof.prep("risk::start_equity", 100_000.0, low=1000.0, high=1e9)
        start_equity = st.number_input("Starting equity $", 1000.0, 1e9, step=1000.0, key="risk::start_equity",
                                       help="Simulated account size at the first bar.")
        prof.prep("risk::sizing", "percent_equity", choices=["percent_equity", "risk_percent"])
        sizing = st.selectbox("Position sizing", ["percent_equity", "risk_percent"], key="risk::sizing",
                              format_func=lambda s: {"percent_equity": "% of equity", "risk_percent": "% risk to stop"}[s],
                              disabled=use_strat_exits and "sizing" in strat_exits,
                              help="% of equity: put a fixed share of the account into each trade. % risk to stop: "
                                   "size so that hitting the stop loses that % of equity (needs a stop).")
        prof.prep("risk::pct", 100, low=1, high=100)
        pct = st.slider("% of equity per trade", 1, 100, key="risk::pct", disabled=sizing != "percent_equity",
                        help="Share of equity used per trade. Never more than the cash available (no leverage).")
        prof.prep("risk::risk", 1.0, low=0.1, high=10.0)
        risk = st.number_input("% of equity risked", 0.1, 10.0, step=0.1, key="risk::risk", disabled=sizing != "risk_percent",
                               help="Loss, as % of equity, if the stop is hit.")
        prof.prep("risk::stop", "none", choices=list(STOPS))
        stop = st.selectbox("Stop loss", list(STOPS), key="risk::stop", format_func=STOPS.get, disabled=use_strat_exits,
                            help="Protective stop. A bar that gaps through the stop fills at its open. 'Strategy's own "
                                 "stop level' uses levels the strategy publishes (e.g. opening-range low, Supertrend line).")
        prof.prep("risk::stop_mult", 2.0, low=0.1, high=20.0)
        stop_mult = st.number_input("Stop ATR multiple", 0.1, 20.0, step=0.1, key="risk::stop_mult", disabled=use_strat_exits,
                                    help="Stop distance in ATRs from the fill price (ATR stops).")
        prof.prep("risk::stop_len", 14, low=2, high=200)
        stop_len = st.number_input("Stop ATR length", 2, 200, step=1, key="risk::stop_len", disabled=use_strat_exits,
                                   help="ATR lookback for ATR stops and targets.")
        prof.prep("risk::stop_pct", 2.0, low=0.01, high=50.0)
        stop_pct = st.number_input("Stop %", 0.01, 50.0, step=0.05, key="risk::stop_pct", disabled=use_strat_exits,
                                   help="Stop distance as % of the fill price (Fixed % stop).")
        prof.prep("risk::target", "none", choices=list(TARGETS))
        target = st.selectbox("Profit target", list(TARGETS), key="risk::target", format_func=TARGETS.get, disabled=use_strat_exits,
                              help="Take-profit level. If a bar touches both stop and target, the stop is assumed first.")
        prof.prep("risk::target_pct", 4.0, low=0.01, high=100.0)
        target_pct = st.number_input("Target %", 0.01, 100.0, step=0.05, key="risk::target_pct", disabled=use_strat_exits,
                                     help="Target distance as % of the fill price.")
        prof.prep("risk::target_mult", 4.0, low=0.1, high=50.0)
        target_mult = st.number_input("Target ATR multiple", 0.1, 50.0, step=0.1, key="risk::target_mult", disabled=use_strat_exits,
                                      help="Target distance in ATRs from the fill price.")
        prof.prep("risk::max_bars", 0, low=0, high=10000)
        max_bars = st.number_input("Time exit after N bars (0 = off)", 0, 10000, step=1, key="risk::max_bars", disabled=use_strat_exits,
                                   help="Close any trade after this many bars, at the next open.")
        prof.prep("risk::slippage", 1.0, low=0.0, high=100.0)
        slippage = st.number_input("Slippage (bps per side)", 0.0, 100.0, step=0.5, key="risk::slippage",
                                   help="Price penalty on every fill, in basis points (1 bp = 0.01%).")
        prof.prep("risk::commission", 0.0, low=0.0, high=1.0)
        commission = st.number_input("Commission $/share", 0.0, 1.0, step=0.001, key="risk::commission", format="%.3f",
                                     help="Per-share commission on each fill. IBKR Pro Fixed charges about $0.005 a share (at least $1 an order).")
        prof.prep("risk::fractional", False)
        fractional = st.checkbox("Fractional shares", key="risk::fractional",
                                 help="Allow fractional share quantities in the backtest.")
        prof.prep("risk::eod_flat", False)
        eod_flat = st.checkbox("Flat at end of each day (intraday)", key="risk::eod_flat", disabled=not intraday,
                               help="Close any position at the last bar of each session; no overnight holding.")

    prof.flush()
    @st.fragment(run_every=2.0)
    def watch_files():
        """Every 2 seconds: if a settings file was edited, refresh the page with the new values."""
        edited = prof.changed_on_disk() or profiles.stamp(app_settings.PATH) != ss.get("toml_stamp")
        if edited and time.time() - ss.get("watch_at", 0) > 1.5:      # never refresh in a tight loop
            ss["watch_at"] = time.time()
            st.rerun(scope="app")

    watch_files()
    st.caption(f"💾 Saved automatically in `strategy_settings/{profiles.path_for(strategy.name).name}`")
    st.button("↺ Reset this strategy's settings", on_click=prof.reset, width="stretch",
              help="Go back to the defaults for this strategy. Symbol, timeframe and dates stay as they are.")
    if prof.problem:
        st.warning(prof.problem)
    if profiles.last_error:
        st.warning(profiles.last_error)
        profiles.last_error = ""

settings = Settings(start_equity=start_equity, direction=direction, sizing=sizing, percent_equity=float(pct),
                    risk_percent=risk, stop=stop, stop_atr_mult=stop_mult, stop_atr_len=int(stop_len),
                    stop_pct=stop_pct, target=target, target_pct=target_pct, target_atr_mult=target_mult,
                    max_bars=int(max_bars), slippage_bps=slippage, commission_per_share=commission,
                    fractional=fractional, eod_flat=eod_flat and intraday)
if use_strat_exits:
    base_exit = dict(stop="none", target="none", max_bars=0, time_exit_at_close=False)
    settings = replace(settings, **{**base_exit, **strat_exits})


# =========================================================================== data
def load_data() -> pd.DataFrame | None:
    if source == "Demo (synthetic)":
        return synthetic_bars(tf, start_d, end_d)
    if not keys_ok():
        st.info("Fill in the Interactive Brokers connection in the sidebar (or switch the data source to Demo).")
        return None
    start_dt = datetime.combine(start_d, dtime.min, tzinfo=timezone.utc)
    # Round "now" down to 10 minutes so reruns hit the cache.
    now = datetime.now(timezone.utc)
    now = now.replace(minute=now.minute // 10 * 10, second=0, microsecond=0)
    end_dt = min(datetime.combine(end_d, dtime.max, tzinfo=timezone.utc), now)
    try:
        with st.spinner(f"Downloading {symbol} {tf} bars from Interactive Brokers…"):
            sess = ib_session()
            ss["ib_ok"] = True
            return cached_bars(sess, symbol, tf, start_dt, end_dt, alp.FEED, regular)
    except Exception as e:                                   # not connected, bad symbol, no data permission...
        st.error(f"Interactive Brokers request failed: {friendly_error(e)}")
        return None


# --------------------------------------------------------------------------- model training (runs in the background)
@st.cache_resource
def train_job() -> dict:
    """Shared by every page, so a refresh does not lose a running training."""
    return {"proc": None, "log": None, "symbols": []}


def training() -> bool:
    proc = train_job()["proc"]
    return proc is not None and proc.poll() is None


def start_training(symbols: list[str]):
    job = train_job()
    if training():
        return
    job["log"] = Path(tempfile.gettempdir()) / "strategy_lab_lstm_training.log"
    conn = ib_conn()
    env = {**os.environ, "IB_HOST": conn["host"], "IB_PORT": str(conn["port"]),
           "IB_CLIENT_ID": str(conn["client_id"] + 1), "IB_ACCOUNT": conn["account"], "PYTHONIOENCODING": "utf-8"}
    script = Path(__file__).resolve().parent / "train_lstm.py"
    with open(job["log"], "w", encoding="utf-8") as f:
        job["proc"] = subprocess.Popen([sys.executable, str(script), *symbols], stdout=f, stderr=subprocess.STDOUT, env=env)
    job["symbols"] = symbols


live_banner_box = st.container()
tab_bt, tab_replay, tab_live, tab_orders, tab_train, tab_data = st.tabs(
    ["📊 Backtest", "⏯️ Replay", "🔴 Live paper", "🧾 Orders", "🧠 Train", "🗂️ Data"])

df = load_data()
if df is not None and df.empty:
    st.warning(f"No bars returned for {symbol} {tf} in that range.")
    df = None

if df is not None:
    with st.spinner(f"Running {strategy.name}…"):
        sig, res = run_strategy(df, strategy, params, settings)
    warm = strategy.warmup(params)
    label = "demo data" if source != IB else IB


# =========================================================================== backtest tab
with tab_bt:
    if df is not None:
        st.markdown(f"### {symbol} · {tf} · {strategy.name} · {DIRECTIONS[direction]}  \n"
                    f"<span style='color:#64748b'>{len(df):,} bars from {label}, "
                    f"{df.index[0]:%Y-%m-%d %H:%M} → {df.index[-1]:%Y-%m-%d %H:%M} ET. "
                    f"Signals at bar close, fills at next open.</span>", unsafe_allow_html=True)
        if warm >= len(df) - 1:
            st.warning(f"This strategy needs about {warm} bars of warmup but only {len(df)} were loaded, "
                       "so it cannot trade. Extend the date range.")
        for note in strategy.notes(df, params, symbol, alp.FEED, source != IB, direction):
            st.warning(note)
        show_metrics(res.metrics)
        if use_combo:
            st.markdown("**Together or alone?** Same stock, dates and direction. Each one alone uses its own exit rules.")
            rows = [(strategy.name + " (together)", res)]
            for s_one, p_one in strategy.pairs(params):
                base = replace(settings, sizing="percent_equity", percent_equity=float(pct), stop="none", target="none",
                               max_bars=0, time_exit_at_close=False)
                rows.append((s_one.name + " alone",
                             run_strategy(df, s_one, p_one, replace(base, **s_one.exits(p_one)))[1]))
            keep = ("Total return %", "Max drawdown %", "Sharpe", "Trades", "Win rate %", "Profit factor")
            st.dataframe(pd.DataFrame([{"": n, **{k: fmt_metric(k, r_.metrics.get(k)) for k in keep}} for n, r_ in rows]),
                         width="stretch", hide_index=True)
            if len(res.trades) < 20:
                st.warning(f"Only {len(res.trades)} completed trades together. That is too few to tell skill from luck.")
        fig = build_figure(df, sig, res.trades, res.equity, res.stops, intraday, title=f"{symbol} {tf}",
                           start_equity=settings.start_equity, open_trade=res.final_state["open_trade"],
                           targets=res.targets)
        st.plotly_chart(fig, width="stretch", key="bt_chart")
        st.subheader("Trades")
        if len(res.trades):
            t = res.trades.copy()
            st.dataframe(t.style.format({"entry_price": "{:.2f}", "exit_price": "{:.2f}", "shares": "{:,.2f}",
                                         "pnl": "{:,.2f}", "return_pct": "{:.2f}%"}),
                         width="stretch", height=320)
            st.download_button("Download trades CSV", t.to_csv(index=False), f"{symbol}_{strat_name}_trades.csv",
                               help="Every completed trade with entry/exit time, price, P&L and exit reason.")
        else:
            st.caption("No completed trades in this window.")
        if res.final_state["open_trade"]:
            st.info("Open position at the end of the data: " + ", ".join(
                f"{k}: {v:,.2f}" if isinstance(v, float) else f"{k}: {v}" for k, v in res.final_state["open_trade"].items()))


# =========================================================================== replay tab
with tab_replay:
    if df is None:
        st.caption("Load data first.")
    elif len(df) - 1 <= warm + 1:
        st.warning(f"Only {len(df)} bars, but this strategy needs about {warm} bars of warmup. "
                   "Extend the date range or use a shorter timeframe.")
    else:
        n = len(df)
        min_i = warm + 1
        ss.setdefault("replay_i", min_i)
        ss.replay_i = int(np.clip(ss.replay_i, min_i, n - 1))
        c1, c2, c3, c4 = st.columns([1, 1, 2, 2])
        if c1.button("▶ Play" if not ss.get("playing") else "⏸ Pause", width="stretch",
                     help="Step forward automatically. Pause any time and drag the slider."):
            ss.playing = not ss.get("playing", False)
            st.rerun()
        if c2.button("⏮ Reset", width="stretch", help="Jump back to the first bar after the warmup."):
            ss.replay_i, ss.playing = min_i, False
            st.rerun()
        prof.prep("replay_speed", 5, choices=[1, 2, 5, 10, 25, 50])
        prof.prep("replay_window", 300, choices=[100, 200, 300, 500, 1000])
        speed = c3.select_slider("Bars per tick", [1, 2, 5, 10, 25, 50], key="replay_speed",
                                 help="How many bars each playback step advances.")
        window = c4.select_slider("Visible bars", [100, 200, 300, 500, 1000], key="replay_window",
                                  help="How many of the most recent bars the replay chart shows.")

        @st.fragment(run_every=0.6 if ss.get("playing") else None)
        def replay_view():
            if ss.get("playing"):
                ss.replay_i = min(ss.replay_i + speed, n - 1)
                if ss.replay_i >= n - 1:
                    ss.playing = False
            i = st.slider("Bar", min_i, n - 1, key="replay_i", help="The replay shows the market as of this bar.")
            # Only bars 0..i are used: the strategy is causal and the engine is re-run on the slice.
            part = df.iloc[: i + 1]
            s_part, r_part = run_strategy(part, strategy, params, settings, sig=slice_signals(sig, i + 1))
            view = part.iloc[-window:]
            tr = r_part.trades
            if len(tr):
                tr = tr[tr.exit_time >= view.index[0]]
            pos = r_part.position.iloc[-1]
            pos_txt = f"LONG {pos:,.2f} sh" if pos > 0 else (f"SHORT {-pos:,.2f} sh" if pos < 0 else "flat")
            nxt = r_part.final_state
            order = {1: "buy", -1: "sell short", 0: "close"}.get(nxt["pending"], None) if nxt["pending"] is not None else None
            if nxt["stop_order"]:
                order = f"{'buy' if nxt['stop_order'][0] > 0 else 'sell short'} stop @ {nxt['stop_order'][1]:.2f}"
            st.caption(f"{part.index[-1]:%Y-%m-%d %H:%M} ET · equity ${r_part.equity.iloc[-1]:,.0f} · {pos_txt}"
                       f" · next bar: {order or 'no order'}")
            fig = build_figure(view, s_part, tr, r_part.equity.reindex(view.index), r_part.stops, intraday,
                               title=f"Replay · {symbol} {tf}", start_equity=None,
                               open_trade=r_part.final_state["open_trade"], targets=r_part.targets)
            st.plotly_chart(fig, width="stretch", key="replay_chart")
            show_metrics({k: v for k, v in r_part.metrics.items()
                          if k in ("Total return %", "Max drawdown %", "Trades", "Win rate %", "Profit factor")})

        replay_view()


# =========================================================================== live tab
def live_log(msg: str):
    ss.live["log"].insert(0, f"{datetime.now():%H:%M:%S}  {msg}")
    ss.live["log"] = ss.live["log"][:200]


def reconcile(tc, want: int, qty: float):
    """Move the paper position one step toward `want` (+1 long, 0 flat, -1 short).
    A reversal takes two polls: close first, then open once the close has filled."""
    if alp.open_orders(tc, symbol, exclude=ss.live.get("stop_order_id")):
        live_log("Waiting for open orders to fill before sending more")
        return
    held = alp.position_qty(tc, symbol)
    cur = int(np.sign(held))
    if cur == want:
        return
    if held != 0:
        side = "sell" if held > 0 else "buy"
        o = alp.submit_market(tc, symbol, abs(held), side)
        live_log(f"ORDER {side} {abs(held):g} {symbol} to close → {getattr(o.status, 'value', o.status)}")
        return
    side = "buy" if want > 0 else "sell"
    o = alp.submit_market(tc, symbol, qty, side)
    live_log(f"ORDER {side} {qty:g} {symbol} to open {'long' if want > 0 else 'short'} → "
             f"{getattr(o.status, 'value', o.status)}")


with tab_live:
    live_paused = ""
    if source != IB or not keys_ok():
        live_paused = "it needs the Interactive Brokers data source and connection"
        st.info("Live paper mode needs the Interactive Brokers data source and connection (sidebar).")
    else:
        st.markdown(f"#### {symbol} · {tf} · {strategy.name} · {DIRECTIONS[direction]}")
        st.caption("Polls Interactive Brokers for new bars, evaluates the strategy on each **closed** bar and, if enabled, "
                   "sends orders to your **paper** account when the strategy's target position changes. Stops and "
                   "targets are checked on closed bars and acted on with market orders. Stop-entry strategies get a "
                   "real stop order for the next bar. Keep this tab open: the loop runs only while the page is open.")
        for note in strategy.live_notes():
            st.warning(note)
        blocked = strategy.live_block(live_params, symbol)
        if strategy.trainable and not blocked:
            if tf not in ("5 Min", "15 Min", "30 Min"):
                blocked = "Use a 5, 15 or 30 minute chart for this strategy."
            elif not regular:
                blocked = "Turn on 'Regular hours only' for this strategy."
        if blocked:
            st.error(blocked)
        c1, c2, c3, c4 = st.columns(4)
        prof.prep("live_lookback", min(5000, max(500, warm + 100)) if df is not None else 500, low=100, high=5000, auto=True)
        prof.prep("live_refresh", 30 if intraday else 300, low=5, high=600, auto=True)
        prof.prep("live_qty", 10, low=1, high=100_000)
        lookback = c1.number_input("Bars of history", 100, 5000, step=50, key="live_lookback",
                                   help="Bars the strategy is recomputed on at each check. Must cover the warmup.")
        refresh = c2.number_input("Check every (s)", 5, 600, step=5, key="live_refresh",
                                  help="How often to ask Interactive Brokers for a newly closed bar.")
        order_qty = c3.number_input("Order size (shares)", 1, 100_000, step=1, key="live_qty",
                                    help="Shares per entry (long or short). Exits close the whole position.")
        sync = c4.checkbox("Sync position on start", value=False, key="live_sync",
                           help="Off: only act on signals that appear after you press Start. On: if the strategy "
                                "is already long or short, open that position right away.")
        place = st.toggle("Place orders on my IB paper account", value=False, key="live_place",
                          help="Off: the loop only logs what it would do. On: it sends paper orders.")
        if place:
            st.warning("Orders will be sent to your Interactive Brokers **paper** account (no real money). Any other "
                       "account is refused.")
            if direction != "long":
                st.caption("Short selling needs a margin paper account and shares IB can borrow.")
        # Changing any of these pauses the loop; the open trade may belong to something else.
        config_key = (symbol, tf, strat_name, strategy.version(live_params), tuple(ib_conn().values()))
        # Changing any of these is picked up at the next closed bar.
        detail_key = (tuple(sorted(live_params.items())), direction, str(settings), regular, int(lookback))

        b1, b2, _ = st.columns([1, 1, 4])
        running = ss.live["running"]
        mismatch = running and ss.live["key"] != config_key
        label = "▶ Start" if not running else ("⟳ Restart" if mismatch else "▶ Running…")
        if b1.button(label, type="primary", width="stretch", disabled=bool(blocked) or (running and not mismatch),
                     key="live_start_btn",
                     help="Grey while live trading is running. Press Stop first to start over."):
            ss.live.update(running=True, last_bar=None, last_target=None, desired=None, key=config_key, detail=detail_key,
                           checked=None, error="", since=time.time())
            live_log(f"Started {strat_name} on {symbol} {tf} ({DIRECTIONS[direction]})")
            st.rerun()                                       # redraw the buttons and the banner at once
        if b2.button("■ Stop", width="stretch", disabled=not running, key="live_stop_btn",
                     help="Stop live trading. Open paper positions are left as they are."):
            ss.live["running"] = False
            live_log("Stopped")
            st.rerun()
        if running:
            if mismatch:
                live_paused = "the symbol, timeframe, strategy, model or IB connection changed"
                st.warning("Live trading is paused: the symbol, timeframe, strategy, model or IB connection changed. "
                           "Press Restart to trade the new one, or change it back.")
            elif blocked:
                live_paused = "this strategy can't trade live with these settings (see the Live paper tab)"
                st.warning("Live trading is paused until the problem above is fixed.")

        @st.fragment(run_every=float(refresh) if ss.live["running"] else None)
        def live_view():
            lv = ss.live
            if not lv["running"] and not st.button("Check account & latest signal",
                                                   help="Fetch the account and evaluate the strategy once."):
                st.caption("Stopped. Press Start to begin polling, or check the account once.")
                if lv["log"]:
                    st.code("\n".join(lv["log"][:40]), language=None)
                return
            try:
                tc = ib_session()
                is_open, clock_txt = alp.market_is_open(tc, symbol)
                acct = alp.account_summary(tc)
                held = alp.position_qty(tc, symbol)
            except Exception as e:
                lv["error"] = f"Interactive Brokers error: {friendly_error(e)}"
                st.error(lv["error"])
                return
            m = st.columns(6)
            m[0].metric("Paper equity", f"${acct['Equity']:,.0f}", help="Net liquidation value of the IB account.")
            m[1].metric("Buying power", f"${acct['Buying power']:,.0f}", help="Buying power of the IB account.")
            m[2].metric(f"{symbol} position", f"{held:g} sh", help="Shares held in the paper account (negative = short).")
            m[3].metric("Loop", "running" if lv["running"] else "stopped")
            m[4].metric("Orders", "ON" if place else "off")
            m[5].metric("Market", "open" if is_open else "closed")
            st.caption(clock_txt)

            span = alp.bar_duration(tf) * int(lookback)
            start = datetime.now(timezone.utc) - (span * 5.8 if intraday else span * 1.6) - timedelta(days=5)
            anchor = strategy.live_start(live_params)
            if anchor is not None:
                start = anchor.to_pydatetime()
            try:
                bars = alp.fetch_bars(tc, symbol, tf, start, None, alp.FEED, regular)
            except Exception as e:
                lv["error"] = f"Data request failed: {friendly_error(e)}"
                st.error(lv["error"])
                return
            bars = alp.drop_incomplete_last_bar(bars, tf)
            if anchor is None:
                bars = bars.iloc[-int(lookback):]
            if len(bars) < 30:
                lv["error"] = "Not enough closed bars yet."
                st.warning(lv["error"])
                return
            late = (pd.Timestamp.now(tz=alp.NY) - bars.index[-1] - alp.bar_duration(tf)).total_seconds() / 60
            if intraday and is_open and late > 5:
                st.warning(f"The newest closed bar is {late:.0f} minutes old. Your IB account probably gets delayed "
                           f"prices for {symbol}, so signals come late and orders fill at later prices.")
            live_settings = replace(settings, eod_flat=False)
            s_live, r_live = run_strategy(bars, strategy, live_params, live_settings,
                                          sig=strategy.run(bars, **live_params))
            fs = r_live.final_state
            target = fs["target"]
            last_bar = bars.index[-1]

            if lv["running"] and lv["key"] == config_key and not blocked:
                try:
                    lv["error"] = ""
                    changed = lv["detail"] != detail_key
                    new_bar = last_bar != lv["last_bar"]
                    if lv["last_bar"] is None:
                        live_log(f"First evaluation on bar {last_bar:%Y-%m-%d %H:%M}: strategy is "
                                 f"{ {1: 'LONG', -1: 'SHORT', 0: 'FLAT'}[target] }")
                        lv["desired"] = target if sync else None
                    elif new_bar:
                        live_log(f"New bar {last_bar:%Y-%m-%d %H:%M} close {bars.close.iloc[-1]:.2f}")
                        want = live_rules.on_new_bar(lv["desired"], lv["last_target"], lv["last_bar"], target,
                                                     r_live.wanted, changed)
                        if changed:
                            live_log("New settings are now in use")
                        if want != lv["desired"]:
                            live_log(f"SIGNAL → { {1: 'LONG', -1: 'SHORT', 0: 'FLAT'}[want] }")
                        lv["desired"] = want
                    if new_bar:
                        lv["detail"], changed = detail_key, False
                    if changed and place and lv.get("stop_order_id"):
                        alp.cancel_order(tc, lv["stop_order_id"])      # it was made with the old settings
                        lv["stop_order_id"] = None
                        live_log("Cancelled the waiting stop order: settings changed")
                    if new_bar and place:
                        # cancel last bar's unfilled stop-entry order, place a new one if the strategy wants it
                        if lv.get("stop_order_id"):
                            alp.cancel_order(tc, lv["stop_order_id"])
                            lv["stop_order_id"] = None
                        so = fs["stop_order"]
                        if so and held == 0 and lv["last_bar"] is not None:
                            side = "buy" if so[0] > 0 else "sell"
                            o = alp.submit_stop(tc, symbol, order_qty, side, round(float(so[1]), 2))
                            lv["stop_order_id"] = str(o.id)
                            live_log(f"ORDER {side} stop {order_qty} @ {so[1]:.2f} for the next bar")
                    # While new settings wait for the bar to close, only closing is allowed.
                    if place and lv["desired"] is not None and not (changed and held == 0):
                        reconcile(tc, lv["desired"], order_qty)
                    lv["last_bar"] = last_bar
                    if not changed:                          # waiting settings must not count as a signal
                        lv["last_target"] = target
                    lv["checked"] = time.time()
                except Exception as e:
                    lv["error"] = friendly_error(e)
                    live_log(f"ERROR {lv['error']}")

            if lv["running"] and lv["key"] == config_key and not blocked and lv["detail"] != detail_key:
                st.info("New settings are waiting. Live trading uses them when the next bar closes.")
            tgt_txt = {1: "🟢 LONG", -1: "🔴 SHORT", 0: "⚪ FLAT"}[target]
            extra = f" · pending stop order @ {fs['stop_order'][1]:.2f}" if fs["stop_order"] else ""
            st.markdown(f"**Strategy target:** {tgt_txt}{extra} · last closed bar {last_bar:%Y-%m-%d %H:%M} ET · "
                        f"checked {datetime.now():%H:%M:%S}")
            view = bars.iloc[-250:]
            tr = r_live.trades
            if len(tr):
                tr = tr[tr.exit_time >= view.index[0]]
            fig = build_figure(view, s_live, tr, None, r_live.stops.reindex(view.index), intraday,
                               title=f"Live · {symbol} {tf} (simulated trades on this window)",
                               open_trade=fs["open_trade"], height=560, targets=r_live.targets)
            st.plotly_chart(fig, width="stretch", key="live_chart")
            cl, co = st.columns(2)
            cl.markdown("**Event log**")
            cl.code("\n".join(lv["log"][:40]) or "(empty)", language=None)
            co.markdown("**Recent paper orders**")
            try:
                orders = alp.recent_orders(tc, symbol)
                if len(orders):
                    co.dataframe(orders, width="stretch", height=300)
                else:
                    co.caption("None")
            except Exception as e:
                co.caption(f"Could not load orders: {friendly_error(e)}")

        live_view()


@st.fragment(run_every=2.0 if ss.live["running"] else None)
def live_banner():
    """Across the top of every tab: is live trading running right now?"""
    lv = ss.live
    if not lv["running"]:
        color, head, text = "#616161", "■ LIVE TRADING IS STOPPED", "Press Start in the Live paper tab to run it."
    else:
        what = f"{lv['key'][2]} on {lv['key'][0]} ({lv['key'][1]})"
        orders = "Paper orders ON" if ss.get("live_place") else "Paper orders OFF (watching only)"
        seen = lv.get("checked")
        check = f"Last check {datetime.fromtimestamp(seen):%H:%M:%S}" if seen else "First check is under way"
        late = time.time() - (seen or lv.get("since") or 0) > 3 * float(ss.get("live_refresh") or 60) + 30
        if live_paused:
            color, head, text = "#e65100", "⏸ LIVE TRADING IS PAUSED", f"{what}. Reason: {live_paused}."
        elif lv.get("error"):
            color, head, text = "#b71c1c", "⚠ LIVE TRADING HAS A PROBLEM", f"{what}. {lv['error']} {check}. Still trying."
        elif late:
            color, head, text = "#b71c1c", "⚠ LIVE TRADING IS NOT RESPONDING", f"{what}. {check}. Press Stop, then Start."
        else:
            color, head, text = "#2e7d32", "● LIVE TRADING IS RUNNING", f"{what} · {orders} · {check}"
    st.markdown(f'<div class="live-banner" style="background:{color}"><b>{head}</b><br>{html.escape(text)}</div>',
                unsafe_allow_html=True)


with live_banner_box:
    live_banner()


# =========================================================================== orders tab
def order_text(side, qty, sym, kind, limit, stop, tif, outside):
    move = "rises to" if side == "buy" else "falls to"
    if kind == "MKT":
        how = "at the market price"
    elif kind == "LMT":
        how = f"at ${limit:,.2f} or better"
    elif kind == "STP":
        how = f"at the market once the price {move} ${stop:,.2f}"
    else:
        how = f"once the price {move} ${stop:,.2f}, then at ${limit:,.2f} or better"
    return (f"**{side.upper()} {int(qty):,} {sym}** {how}, "
            f"{'today only' if tif == 'DAY' else 'until filled or cancelled'}"
            f"{', also outside regular hours' if outside else ''}.")


with tab_orders:
    if source != IB or not keys_ok():
        st.info("Placing orders needs the Interactive Brokers data source and connection (sidebar).")
    else:
        try:
            osess = ib_session()
            o_acct = osess.account
            o_sum = alp.account_summary(osess)
        except Exception as e:
            osess = None
            st.error(f"Interactive Brokers error: {friendly_error(e)}")
        if osess is not None and not alp.is_paper(o_acct):
            st.error(f"TWS is logged in to account {o_acct}, which is not a paper account. This app only places orders "
                     "on paper accounts. Log in to TWS with your paper trading login.")
        elif osess is not None:
            m = st.columns(4)
            m[0].metric("Paper account", f"…{o_acct[-4:]}", help="The Interactive Brokers paper account orders go to.")
            m[1].metric("Equity", f"${o_sum['Equity']:,.0f}", help="Net liquidation value.")
            m[2].metric("Buying power", f"${o_sum['Buying power']:,.0f}", help="What IB lets you buy, including margin.")
            m[3].metric("Cash", f"${o_sum['Cash']:,.0f}")

            st.markdown("#### New order")
            if ss.live["running"] and ss.get("live_place"):
                st.warning(f"Live trading is running on {ss.live['key'][0]} with orders ON. It manages that symbol's "
                           "whole position, so it may undo a trade you place by hand in the same symbol.")
            ss.setdefault("ord_symbol", symbol)
            c = st.columns([2, 2, 2, 3])
            o_sym = c[0].text_input("Symbol", key="ord_symbol", help="Any US stock or ETF.").strip().upper()
            o_side = c[1].radio("Side", ["buy", "sell"], horizontal=True, key="ord_side",
                                format_func=str.capitalize,
                                help="Sell with no shares held opens a short (needs a margin account and shares to borrow).")
            o_qty = c[2].number_input("Shares", 1, 1_000_000, value=1, step=1, key="ord_qty")
            o_kind = c[3].selectbox("Order type", list(alp.ORDER_TYPES), format_func=alp.ORDER_TYPES.get, key="ord_kind",
                                    help="Market: fill now at the best price. Limit: only at your price or better. "
                                         "Stop: becomes a market order when the price reaches the stop. "
                                         "Stop limit: becomes a limit order when the price reaches the stop.")
            try:
                q = alp.quote(osess, o_sym) if o_sym else None
            except Exception as e:
                q = None
                st.error(f"No quote for {o_sym}: {friendly_error(e)}")
            if q:
                fmt = lambda v: "–" if v != v else f"${v:,.2f}"
                when = f" at {q['time']:%H:%M} ET" if q["time"] is not None else ""
                st.caption(f"{o_sym}: last trade {fmt(q['price'])}{when} · previous close {fmt(q['close'])}. "
                           "From the latest 1-minute bar, not a live quote.")
                age = (pd.Timestamp.now(tz=alp.NY) - q["time"]).total_seconds() / 60 if q["time"] is not None else 0
                if age > 5 and alp.market_is_open(osess, o_sym)[0]:
                    st.warning(f"That price is {age:.0f} minutes old: your IB account gets delayed prices for {o_sym}. "
                               "A market order fills at today's real price, which may be different.")
            ref = q["price"] if q and q["price"] == q["price"] else 0.0
            c = st.columns([2, 2, 2, 3])
            o_limit = c[0].number_input("Limit price $", 0.0, 1e7, value=round(ref, 2), step=0.01, format="%.2f",
                                        key=f"ord_limit::{o_sym}", disabled=o_kind not in ("LMT", "STP LMT"),
                                        help="The worst price you accept: the most you pay, or the least you sell for.")
            o_stop = c[1].number_input("Stop price $", 0.0, 1e7, value=round(ref, 2), step=0.01, format="%.2f",
                                       key=f"ord_stop::{o_sym}", disabled=o_kind not in ("STP", "STP LMT"),
                                       help="The price that triggers the order.")
            o_tif = c[2].selectbox("Good for", list(alp.TIFS), format_func=alp.TIFS.get, key="ord_tif",
                                   help="Today only: cancelled at the close if not filled. Until cancelled: stays "
                                        "working until it fills or you cancel it.")
            o_out = c[3].checkbox("Also outside regular hours", key="ord_outside", disabled=o_kind != "LMT",
                                  help="Let a limit order fill before 9:30 and after 16:00 ET.")
            o_out = o_out and o_kind == "LMT"
            lim = o_limit if o_kind in ("LMT", "STP LMT") else None
            stp = o_stop if o_kind in ("STP", "STP LMT") else None
            problem = alp.order_problem(o_qty, o_kind, lim, stp, o_tif, o_out) if o_sym else "Enter a symbol."
            if problem:
                st.error(problem)
            else:
                st.markdown(order_text(o_side, o_qty, o_sym, o_kind, lim, stp, o_tif, o_out))
                px = lim or stp or ref
                if px:
                    st.caption(f"About ${px * o_qty:,.0f} of stock.")
                    if o_side == "buy" and px * o_qty > o_sum["Buying power"]:
                        st.warning("That is more than the buying power. IB will probably reject it.")
                for name, lv in (("limit", lim), ("stop", stp)):
                    if lv and ref and abs(lv / ref - 1) > 0.10:
                        st.warning(f"The {name} price is {abs(lv / ref - 1):.0%} away from the last price. Is that right?")
                if o_kind == "STP" and stp and ref and (stp < ref if o_side == "buy" else stp > ref):
                    st.warning(f"A {o_side} stop {'below' if o_side == 'buy' else 'above'} the current price "
                               "triggers right away.")
                try:
                    held_now = alp.position_qty(osess, o_sym)
                except Exception:
                    held_now = 0.0
                if o_side == "sell" and o_qty > max(held_now, 0):
                    st.warning(f"You hold {held_now:g} {o_sym}. Selling {o_qty:,} opens or adds to a short position.")
            sure = st.checkbox("I have checked this order", key=f"ord_sure::{o_sym}::{o_side}::{o_qty}::{o_kind}::{lim}::{stp}::{o_tif}::{o_out}",
                               help="Ticking this unlocks the Send button. Any change to the order unticks it.")
            if st.button("📨 Send order to my paper account", type="primary", disabled=bool(problem) or not sure,
                         key="ord_send"):
                try:
                    r = alp.submit_order(osess, o_sym, o_side, int(o_qty), o_kind, lim, stp, o_tif, o_out)
                    ss["ord_result"] = ("success" if r.status not in ("Inactive", "Cancelled", "ApiCancelled") else "error",
                                        f"Order sent: {r.status}." + (f" IB says: {r.message}" if r.message else ""))
                except Exception as e:
                    ss["ord_result"] = ("error", f"Not sent: {friendly_error(e)}")
                st.rerun()
            if ss.get("ord_result"):
                kind, text = ss.pop("ord_result")
                (st.success if kind == "success" else st.error)(text)

            st.markdown("#### Working orders")
            try:
                oo = alp.all_open_orders(osess)
                if len(oo):
                    st.dataframe(oo.drop(columns="id"), width="stretch", hide_index=True)
                    labels = {r.id: f"{r.side} {r.qty:g} {r.symbol} {r.type} ({r.status}, from {r['from']})"
                              for _, r in oo.iterrows()}
                    c1, c2 = st.columns([4, 1])
                    pick = c1.selectbox("Order to cancel", list(labels), format_func=labels.get, key="ord_cancel_pick")
                    if c2.button("✖ Cancel it", width="stretch", key="ord_cancel_btn"):
                        try:
                            ss["ord_result"] = ("success", f"Cancel sent: {alp.cancel(osess, pick)}.")
                        except Exception as e:
                            ss["ord_result"] = ("error", f"Could not cancel: {friendly_error(e)}")
                        st.rerun()
                else:
                    st.caption("None.")
            except Exception as e:
                st.error(f"Could not load orders: {friendly_error(e)}")

            st.markdown("#### Positions")
            try:
                pf = alp.portfolio(osess)
                if len(pf):
                    st.dataframe(pf.style.format({"avg cost": "${:,.2f}", "price": "${:,.2f}", "value": "${:,.0f}",
                                                  "unrealised P&L": "${:,.0f}"}), width="stretch", hide_index=True)
                else:
                    st.caption("None.")
            except Exception as e:
                st.error(f"Could not load positions: {friendly_error(e)}")
            if o_sym:
                st.markdown(f"#### Recent {o_sym} orders")
                try:
                    ro_ = alp.recent_orders(osess, o_sym)
                    if len(ro_):
                        st.dataframe(ro_, width="stretch", hide_index=True)
                    else:
                        st.caption("None.")
                except Exception as e:
                    st.error(f"Could not load orders: {friendly_error(e)}")
            st.button("⟳ Refresh", key="ord_refresh", help="Reload the quote, orders and positions.")


# =========================================================================== train tab
with tab_train:
    if not strategy.trainable:
        st.info("Training is for the LSTM. Pick Category 'Machine learning' and Strategy 'LSTM high/low'.")
    elif source != IB or not keys_ok():
        st.info("Training needs the Interactive Brokers data source and connection (sidebar).")
    else:
        import lstm_model as lstm
        st.markdown("#### Train the LSTM on any symbol")
        st.caption("Downloads every 30-minute bar since 2016. The oldest 80% teaches the network, the next 10% tunes the "
                   "trading rules, and the newest 10% is a fair backtest the model has never seen. Takes a few minutes "
                   "per symbol. You can keep using the app.")
        text = st.text_input("Symbols to train", value=symbol, key=f"train::{symbol}",
                             help="One or more symbols, separated by commas or spaces. At least 2 years of history each.")
        want = list(dict.fromkeys(x.upper() for x in re.split(r"[,\s]+", text) if x))
        bad = [x for x in want if not lstm.valid_symbol(x)]
        live_now = ss.live["running"] and ss.live["key"][0] in want and "LSTM" in ss.live["key"][2]
        if bad:
            st.error("Not valid symbols: " + ", ".join(bad))
        if live_now:
            st.warning("Stop live trading on this symbol before retraining its model.")
        if st.button("🧠 Train and backtest", type="primary", disabled=bool(bad or live_now or not want or training()),
                     help="Trains each symbol, then backtests it on unseen dates. Replaces that symbol's percent model."):
            start_training(want)
            st.rerun()

        @st.fragment(run_every=2.0 if training() else None)
        def train_view():
            job = train_job()
            if job["proc"] is None:
                return
            if training():
                st.info("Training " + ", ".join(job["symbols"]) + "…")
            elif ss.get("train_seen") != job["proc"].pid:
                ss["train_seen"] = job["proc"].pid
                st.rerun()                                   # whole page: the backtest picks up the new model
            elif job["proc"].returncode:
                st.error("At least one symbol failed. See the log.")
            else:
                st.success("Finished: " + ", ".join(job["symbols"]))
            st.code(Path(job["log"]).read_text(encoding="utf-8", errors="replace")[-4000:] or "(starting)", language=None)

        train_view()
        rows = []
        for name in lstm.available():
            m = lstm.meta(name)
            res_m = m.get("results", {})
            if "test" in res_m:
                rows.append({"Symbol": m["symbol"], "Unseen dates start after": m["tune_end"],
                             "LSTM on new data %": res_m["test"]["return_pct"], "Trades": res_m["test"]["trades"],
                             "No-AI guess %": res_m.get("baseline_test", {}).get("return_pct"),
                             "Just holding %": res_m["test_buy_hold_pct"],
                             "Tuning period % (too rosy)": res_m["tune"]["return_pct"]})
        if rows:
            st.markdown("**Trained models**")
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


# =========================================================================== data tab
with tab_data:
    if df is None:
        st.caption("Load data first.")
    else:
        st.dataframe(df.tail(500), width="stretch", height=420)
        st.download_button("Download bars CSV", df.to_csv(), f"{symbol}_{tf.replace(' ', '')}.csv",
                           help="All loaded bars as CSV.")
        if source == IB:
            if st.button("Clear download cache", help="Force the next run to download fresh bars from Interactive Brokers."):
                cached_bars.clear()
                st.rerun()
    st.markdown("**Stored market data (DuckDB + Parquet)**")
    if not store.enabled():
        st.caption("Off. Set enabled = true under [storage] in settings.toml to turn it on.")
    else:
        try:
            saved = store.summary()
            if store.last_error:
                st.warning(f"The last download did not use the stored files: {store.last_error}")
            st.caption(f"{saved['Bars'].sum():,} bars stored. Each bar is downloaded once, then read from "
                       f"`{store.folder()}`.")
            st.dataframe(saved, width="stretch", hide_index=True)
            if st.button(f"Delete stored {symbol} data", help="Removes this symbol's stored files. It is downloaded "
                                                             "again the next time you need it."):
                store.delete(symbol)
                cached_bars.clear()
                st.rerun()
        except Exception as e:                               # folder missing, locked or not writable
            st.warning("The stored files are not available, so the app downloads from Interactive Brokers each time. "
                       f"{str(e).strip().splitlines()[0][:200]}")

prof.flush()
