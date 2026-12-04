"""Saved strategy settings, checked in the real app with made-up prices and a temporary folder.

Run:  python strategy_app/tests/test_profiles.py   (or pytest)
"""
import json
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import combine as cb                                 # noqa: E402
import profiles                                      # noqa: E402
import settings                                      # noqa: E402
import store                                         # noqa: E402
from strategies import REGISTRY                      # noqa: E402
from streamlit.testing.v1 import AppTest             # noqa: E402

A, B = "RSI & oscillators", "Supertrend"


class Lab:
    """A temporary settings folder, no connection to Interactive Brokers, and a way to open a fresh copy of the app."""

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old, profiles.FOLDER, profiles.last_error = profiles.FOLDER, Path(self.tmp.name), ""
        cfg = {k: dict(v) for k, v in settings.DEFAULTS.items()}
        self.p = mock.patch.object(settings, "load", lambda: {**{k: dict(v) for k, v in cfg.items()}, "error": None})
        self.p.start()
        self.f = mock.patch.object(store, "folder", lambda: Path(self.tmp.name) / "market_data")   # never the real prices
        self.f.start()
        import data

        def no_ib(**k):
            raise ConnectionError("tests never connect to Interactive Brokers")
        self.c = mock.patch.object(data, "connect", no_ib)
        self.c.start()
        return self

    def __exit__(self, *a):
        self.p.stop()
        self.f.stop()
        self.c.stop()
        profiles.FOLDER = self.old
        self.tmp.cleanup()

    def app(self):
        return ok(AppTest.from_file(str(APP / "app.py"), default_timeout=120).run())

    def saved(self, name):
        return json.loads(profiles.path_for(name).read_text(encoding="utf-8"))["settings"]


def ok(at):
    assert not at.exception, at.exception
    return at


def w(at, key):
    for kind in ("selectbox", "number_input", "checkbox", "text_input", "date_input", "slider", "radio", "select_slider", "toggle"):
        for x in at.get(kind):
            if x.key == key:
                return x
    raise KeyError(key)


def put(at, key, v):
    w(at, key).set_value(v)
    return ok(at.run())


def current(at):
    return REGISTRY[w(at, f"strategy::{w(at, 'category').value}").value]


def number_param(s):
    return next(p for p in s.params if p.kind == "int" and p.default + 1 <= p.max)


def test_settings_survive_a_restart_and_switching():
    with Lab() as lab:
        at = lab.app()
        put(at, "category", A)
        s = current(at)
        p = number_param(s)
        key, want = f"p::{s.name}::{p.name}", p.default + 1
        put(at, key, want)
        put(at, "symbol", "AAPL")
        put(at, "risk::slippage", 7.5)
        put(at, f"sx::{s.name}", False)
        put(at, "end", date.today() - timedelta(days=30))
        put(at, "category", B)                                       # another strategy
        assert w(at, "symbol").value == "SPY", "its saved symbol comes back"
        assert w(at, "end").value == date.today(), "a date from another strategy must not carry over"
        assert w(at, "risk::slippage").value == 1.0
        put(at, "risk::slippage", 3.0)
        put(at, "category", A)                                       # and back

        def check(at):
            assert w(at, "category").value == A and w(at, key).value == want and w(at, "symbol").value == "AAPL"
            assert w(at, "risk::slippage").value == 7.5 and w(at, f"sx::{s.name}").value is False
            assert w(at, "end").value == date.today() - timedelta(days=30)
        check(at)
        ok(at.run())
        check(at)
        check(lab.app())                                             # app closed and opened again
        files = "".join(f.read_text(encoding="utf-8") for f in profiles.FOLDER.glob("*.json"))
        assert not any(k in files for k in profiles.NEVER)


def test_switch_and_edit_in_the_same_click_is_kept():
    with Lab() as lab:
        at = lab.app()
        s = current(at)
        w(at, "risk::slippage").set_value(9.0)
        w(at, "category").set_value(A)
        ok(at.run())
        assert lab.saved(s.name)["risk::slippage"] == 9.0


def test_combined_pair_has_its_own_file():
    with Lab() as lab:
        at = lab.app()
        a = current(at)
        p = number_param(a)
        key = f"p::{a.name}::{p.name}"
        put(at, key, p.default + 1)
        put(at, "combine", True)
        assert w(at, key).value == p.default + 1, "a new pair starts from the strategy's own inputs"
        put(at, "combo_window", 12)
        put(at, key, p.default)
        pair = next(v for v in map(lambda f: json.loads(f.read_text(encoding="utf-8")), profiles.FOLDER.glob("*.json"))
                    if " + " in v["strategy"])
        assert pair["settings"]["combo_window"] == 12
        at = lab.app()
        assert w(at, "combine").value and w(at, "combo_window").value == 12 and w(at, key).value == p.default
        put(at, "combine", False)
        assert w(at, key).value == p.default + 1, "the pair must not change the single strategy"


def test_reset_and_untouched_dates_follow_today():
    with Lab() as lab:
        at = lab.app()
        s = current(at)
        assert "end" not in lab.saved(s.name)
        put(at, "risk::slippage", 4.0)
        next(b for b in at.button if "Reset this" in b.label).click()
        ok(at.run())
        assert w(at, "risk::slippage").value == 1.0 and lab.saved(s.name)["risk::slippage"] == 1.0


def test_bad_files_never_break_the_app():
    with Lab() as lab:
        at = lab.app()
        s = current(at)
        path, p = profiles.path_for(s.name), number_param(s)
        key = f"p::{s.name}::{p.name}"
        path.write_text(json.dumps({"strategy": s.name, "settings": {
            key: 10**9, "risk::slippage": "abc", "risk::stop": "nope", "end": "2999-01-01", "start::1 Day": "x",
            "tf": "7 Min", "symbol": 5, "rth": 1, "risk::pct": None}}), encoding="utf-8")
        at = lab.app()
        assert w(at, key).value == p.max and w(at, "risk::slippage").value == 1.0 and w(at, "tf").value == "1 Day"
        path.write_text("{damaged", encoding="utf-8")
        at = lab.app()
        assert any("could not be read" in x.value for x in at.warning)
        assert path.with_name(path.name + ".broken").exists()
        with mock.patch.object(profiles.os, "replace", side_effect=OSError("disk is full")):
            put(at, "risk::slippage", 2.0)
            assert any("not saved" in x.value for x in at.warning)


def test_every_strategy_reloads_exactly_and_has_its_own_file():
    names = list(REGISTRY) + [cb.Combined(a, b).name for a in REGISTRY.values() for b in REGISTRY.values() if a is not b]
    assert len({profiles.path_for(n).name for n in names}) == len(names)
    assert max(len(profiles.path_for(n).name) for n in names) < 150
    for s in REGISTRY.values():
        for p in s.params:
            lim = {} if p.kind in ("bool", "choice") else {"low": p.min, "high": p.max}
            stored = json.loads(json.dumps(p.default))
            assert profiles.clean(stored, p.default, p.choices, **lim) == p.default, (s.name, p.name)


def edit(name, **changes):
    path = profiles.path_for(name)
    d = json.loads(path.read_text(encoding="utf-8"))
    d["settings"].update({k.replace("__", "::"): v for k, v in changes.items()})
    path.write_text(json.dumps(d), encoding="utf-8")


def test_file_edits_are_picked_up_while_running():
    with Lab() as lab:
        at = lab.app()
        s = current(at)
        path = profiles.path_for(s.name)
        edit(s.name, risk__slippage=6, symbol="MSFT", combo_window=9, ib_account="X", live_place=True)
        ok(at.run())
        assert w(at, "risk::slippage").value == 6.0 and w(at, "symbol").value == "MSFT"
        assert "live_place" not in at.session_state or not at.session_state["live_place"]
        assert at.session_state["ib_account"] == ""
        edit(s.name, risk__slippage=500, risk__pct=40)                # one bad value, one good
        ok(at.run())
        assert w(at, "risk::slippage").value == 6.0 and w(at, "risk::pct").value == 40
        assert any("slippage" in x.value for x in at.warning)
        good = path.read_text(encoding="utf-8")
        path.write_text(good[:60], encoding="utf-8")                  # half saved
        ok(at.run())
        assert w(at, "risk::pct").value == 40 and any("has a mistake" in x.value for x in at.warning)
        assert path.read_text(encoding="utf-8") == good[:60], "the half-saved file is left for the user to finish"
        put(at, "risk::pct", 55)                                      # a change on screen still saves everything
        assert lab.saved(s.name)["risk::pct"] == 55 and lab.saved(s.name)["symbol"] == "MSFT"
        edit(s.name, risk__pct=60, risk__stop_len=20)
        put(at, "risk::pct", 70)                                      # same setting changed in both places
        assert w(at, "risk::pct").value == 70 and w(at, "risk::stop_len").value == 20
        assert lab.saved(s.name)["risk::pct"] == 70 and lab.saved(s.name)["risk::stop_len"] == 20
        edit(s.name, end="2024-01-05")
        ok(at.run())
        assert w(at, "end").value == date(2024, 1, 5)
        two = lab.app()                                               # two windows settle on the same values
        put(two, "risk::pct", 33)
        ok(at.run())
        ok(two.run())
        assert w(at, "risk::pct").value == w(two, "risk::pct").value == 33


def test_key_file_edits_are_picked_up():
    with Lab() as lab, tempfile.TemporaryDirectory() as d:
        lab.p.stop()
        with mock.patch.object(settings, "PATH", Path(d) / "settings.toml"), mock.patch.dict("os.environ", clear=False) as env:
            for k in settings.ENV.values():
                env.pop(k, None)
            settings.ensure_file()
            at = lab.app()
            put(at, "source", "Demo (synthetic)")
            text = settings.PATH.read_text(encoding="utf-8")
            settings.PATH.write_text(text.replace('account = ""', 'account = "du123"').replace("port = 7497", "port = 4002"),
                                     encoding="utf-8-sig")
            ok(at.run())
            assert w(at, "ib_account").value == "DU123" and w(at, "ib_port").value == 4002
            settings.PATH.write_text("account = ", encoding="utf-8")
            ok(at.run())
            assert w(at, "ib_account").value == "DU123", "a broken file must not wipe the connection"
        lab.p.start()


def test_live_rules():
    import pandas as pd
    from live import on_new_bar as f
    W = lambda *v: pd.Series(v, index=range(len(v)))
    assert f(None, 0, 1, 1, W(0, 0, 1), False) == 1                   # unchanged settings: act on a new signal
    assert f(1, 1, 1, 1, W(0, 1, 1), False) == 1
    assert f(None, 0, 1, 1, W(1, 1, 1), True) is None                 # an edit alone never opens a trade
    assert f(0, 0, 1, 1, W(1, 1, 1), True) == 0
    assert f(0, 0, 1, 1, W(0, 0, 1), True) == 1                       # a fresh signal does
    assert f(1, 1, 1, 0, W(0, 0, 0), True) == 0                       # new settings would not hold it: close
    assert f(1, 1, 1, -1, W(-1, -1, -1), True) == 0                   # close, but don't reverse on an edit
    assert f(1, 1, 1, 1, W(1, 1, 1), True) == 1
    assert f(None, 0, 1, 1, W(0, 0, 1, 1), True) == 1                 # signal on a bar missed between checks


def test_live_trading_takes_new_settings_at_the_next_bar():
    """The whole live loop against a pretend Interactive Brokers. Nothing is sent anywhere."""
    import numpy as np
    import pandas as pd
    import data as alp
    from strategies import Signals
    ix = pd.bdate_range("2024-01-01", periods=300, tz="America/New_York")
    px = pd.Series(100.0, index=ix)
    every = pd.DataFrame({"open": px, "high": px + 1, "low": px - 1, "close": px, "volume": 1.0})
    st = {"n": 200, "held": 0.0, "orders": [], "fail": False}

    def market(tc, sym, qty, side):
        st["orders"].append((side, qty))
        st["held"] += qty if side == "buy" else -qty
        return mock.Mock(status="filled")
    fakes = dict(connect=lambda **k: None, market_is_open=lambda tc, sym: (True, ""),
                 account_summary=lambda tc: {"Equity": 1.0, "Buying power": 1.0}, position_qty=lambda tc, s: st["held"],
                 fetch_bars=lambda *a, **k: every.iloc[:st["n"]], drop_incomplete_last_bar=lambda b, tf: b,
                 open_orders=lambda *a, **k: [], submit_market=market, cancel_order=lambda *a: None,
                 recent_orders=lambda *a, **k: pd.DataFrame())
    with Lab() as lab, mock.patch.multiple(alp, **fakes):
        at = lab.app()
        s = current(at)
        p = number_param(s)
        key, base = f"p::{s.name}::{p.name}", p.default

        def run(self, df, **kw):
            """Default input: buy at bar 204. Input + 1: never in a trade. Input - or + 2: buys at bar 150."""
            on = {base: [204], base + 1: [], base + 2: [150]}[kw[p.name]]
            e = pd.Series(np.isin(np.arange(len(df)), on), index=df.index)
            return Signals(entry=e, exit=e & False)
        with mock.patch.object(type(s), "run", run), mock.patch.object(type(s), "warmup", lambda *a: 5),                 mock.patch.object(type(s), "version", lambda *a: "v"):
            put(at, "source", "Interactive Brokers")
            put(at, "live_lookback", 300)
            put(at, "live_place", True)
            def look():
                """(banner text, Start button, Stop button)"""
                return (next(m.value for m in at.markdown if 'class="live-banner"' in m.value),
                        *(next(b for b in at.button if b.key == k) for k in ("live_start_btn", "live_stop_btn")))
            text, start, stop = look()
            assert "IS STOPPED" in text and not start.disabled and stop.disabled
            start.click()
            ok(at.run())
            text, start, stop = look()
            assert "IS RUNNING" in text and "orders ON" in text and start.disabled and not stop.disabled, text
            assert at.session_state["live"]["running"] and not st["orders"]

            def bar(n):
                st["n"] = n
                ok(at.run())
            edit(s.name, **{key.replace("::", "__"): base + 2})       # would already be long: an edit must not buy
            ok(at.run())
            assert any("waiting" in x.value for x in at.info)
            bar(201)
            assert not st["orders"] and not any("waiting" in x.value for x in at.info)
            put(at, key, base)                                        # back, changed on screen this time
            bar(202)
            put(at, "live_qty", 25)                                   # order size counts at once
            bar(205)
            assert st["orders"] == [("buy", 25)], st["orders"]
            put(at, key, base + 1)                                    # these settings would not hold the trade
            assert len(st["orders"]) == 1, "nothing happens before the bar closes"
            put(at, key, base)
            bar(206)
            assert len(st["orders"]) == 1, "changed back in time: nothing happens"
            put(at, key, base + 1)
            bar(207)
            assert st["orders"][1:] == [("sell", 25)], st["orders"]
            put(at, "symbol", "AAPL")
            bar(208)
            assert any("paused" in x.value for x in at.warning) and len(st["orders"]) == 2
            text, start, stop = look()
            assert "IS PAUSED" in text and start.label == "⟳ Restart" and not start.disabled and not stop.disabled
            put(at, "source", "Demo (synthetic)")
            assert any("IS PAUSED" in m.value for m in at.markdown)
            put(at, "source", "Interactive Brokers")
            look()[1].click()
            ok(at.run())
            assert "IS RUNNING" in look()[0]
            with mock.patch.object(alp, "market_is_open", side_effect=RuntimeError("<b>no internet</b>")):
                ok(at.run())
                assert "HAS A PROBLEM" in look()[0] and "<b>no internet" not in look()[0]
            ok(at.run())
            assert "IS RUNNING" in look()[0], "recovers by itself"
            look()[2].click()
            ok(at.run())
            text, start, stop = look()
            assert "IS STOPPED" in text and not start.disabled and stop.disabled and len(st["orders"]) == 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
