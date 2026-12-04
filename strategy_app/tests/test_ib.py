"""Interactive Brokers helpers, checked against a pretend IB. Nothing connects anywhere.

Run:  python strategy_app/tests/test_ib.py   (or pytest)
"""
import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace as NS

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data   # noqa: E402

NY = "America/New_York"


class FakeIB:
    """Five-minute TRADES bars around the clock, one 'week' per request, like IB."""

    def __init__(self, account="DU123", first=None):
        self.account, self.first, self.requests, self.placed = account, first, [], []
        self.all = pd.date_range("2026-10-01", "2026-12-04 21:00", freq="5min", tz="UTC")

    def managedAccounts(self):
        return [self.account]

    def isConnected(self):
        return True

    async def reqHeadTimeStampAsync(self, contract, what, useRTH, formatDate):
        return self.first

    async def reqHistoricalDataAsync(self, contract, end, duration, bar, what, useRTH, formatDate, timeout=60, **k):
        self.requests.append((end, duration, bar, what))
        if what == "ADJUSTED_LAST":
            days = pd.bdate_range("2025-11-03", "2026-12-04")
            return [NS(date=d.date(), open=1.0 + i, high=2.0 + i, low=0.5 + i, close=1.5 + i, volume=10) for i, d in enumerate(days)]
        assert duration == "1 W" and bar == "5 mins" and what == "TRADES" and end.tzinfo is not None
        span = self.all[(self.all <= end) & (self.all > end - timedelta(days=7))]
        if self.first is not None:
            span = span[span >= self.first]
        return [NS(date=t.to_pydatetime(), open=1.0, high=1.0, low=1.0, close=float(t.value // 10**9), volume=-1 if i == 0 else 7)
                for i, t in enumerate(span)]

    def placeOrder(self, contract, order):
        self.placed.append(order)
        return NS(order=NS(orderId=5), orderStatus=NS(status="Submitted"))


def session(ib, account=""):
    s = data.Session.__new__(data.Session)
    s.ib, s.wanted_account, s.contracts, s.hours = ib, account, {}, {}
    s.ensure = lambda: s
    s.contract = lambda sym: NS(symbol=sym)
    s.run = lambda make, timeout=0: asyncio.run(make())
    return s


def test_intraday_bars_are_joined_from_weekly_requests():
    ib = FakeIB()
    start, end = datetime(2026, 10, 20, tzinfo=timezone.utc), datetime(2026, 11, 20, 18, tzinfo=timezone.utc)
    df = data.fetch_bars(session(ib), "SPY", "5 Min", start, end, regular_hours=False)
    want = ib.all[(ib.all >= start) & (ib.all <= end)]
    assert len(ib.requests) == 5 and list(df.index) == list(want.tz_convert(NY))
    assert df.index.is_unique and str(df.index.tz) == NY and (df.volume >= 0).all()
    rth = data.fetch_bars(session(FakeIB()), "SPY", "5 Min", start, end)
    assert len(rth) and (rth.index.hour * 60 + rth.index.minute).min() >= 570 and rth.index.hour.max() < 16


def test_history_stops_at_the_first_trade():
    first = datetime(2026, 11, 10, tzinfo=timezone.utc)
    ib = FakeIB(first=first)
    df = data.fetch_bars(session(ib), "NEW", "5 Min", datetime(2020, 1, 1, tzinfo=timezone.utc),
                         datetime(2026, 11, 20, tzinfo=timezone.utc), regular_hours=False)
    assert df.index[0] == pd.Timestamp(first).tz_convert(NY) and len(ib.requests) <= 3


def test_daily_and_weekly_bars():
    ib = FakeIB()
    d = data.fetch_bars(session(ib), "SPY", "1 Day", datetime(2026, 6, 1, tzinfo=timezone.utc))
    assert ib.requests[-1][:2] == ("", "1 Y") and d.index[0] == pd.Timestamp("2026-06-01", tz=NY)
    assert (d.index == d.index.normalize()).all()
    w = data.fetch_bars(session(ib), "SPY", "1 Week", datetime(2026, 6, 3, tzinfo=timezone.utc))
    assert (w.index.day_of_week == 0).all() and w.index[0] == pd.Timestamp("2026-06-01", tz=NY)
    one = d.loc["2026-06-01":"2026-06-05"]
    assert w.iloc[0].tolist() == [one.open.iloc[0], one.high.max(), one.low.min(), one.close.iloc[-1], one.volume.sum()]


def test_orders_only_go_to_paper_accounts():
    paper = FakeIB("DU123")
    o = data.submit_market(session(paper), "SPY", 3, "buy")
    assert o.id == "5" and o.status == "Submitted" and paper.placed[0].action == "BUY"
    assert paper.placed[0].account == "DU123" and paper.placed[0].tif == "DAY"
    data.submit_stop(session(paper), "SPY", 2, "sell", 99.5)
    assert paper.placed[1].orderType == "STP" and paper.placed[1].auxPrice == 99.5
    live = FakeIB("U999")
    with pytest.raises(PermissionError):
        data.submit_market(session(live), "SPY", 3, "buy")
    with pytest.raises(PermissionError):
        data.submit_stop(session(live), "SPY", 3, "buy", 1.0)
    assert not live.placed
    with pytest.raises(ValueError):
        session(paper, "DU999").account                                # not in this login


def test_order_types():
    ib = FakeIB("DU123")
    s = session(ib)
    data.submit_order(s, "SPY", "buy", 3, "MKT")
    data.submit_order(s, "SPY", "sell", 2, "LMT", limit=101.234, tif="GTC", outside_rth=True)
    data.submit_order(s, "SPY", "sell", 1, "STP", stop=95)
    data.submit_order(s, "SPY", "buy", 4, "STP LMT", limit=106, stop=105)
    got = [(o.action, o.totalQuantity, o.orderType, o.lmtPrice, o.auxPrice, o.tif, o.outsideRth, o.account) for o in ib.placed]
    assert got == [("BUY", 3, "MKT", None, None, "DAY", False, "DU123"),
                   ("SELL", 2, "LMT", 101.23, None, "GTC", True, "DU123"),
                   ("SELL", 1, "STP", None, 95.0, "DAY", False, "DU123"),
                   ("BUY", 4, "STP LMT", 106.0, 105.0, "DAY", False, "DU123")], got
    for bad in [dict(qty=0), dict(qty=1.5), dict(kind="LMT"), dict(kind="STP"), dict(kind="STP LMT", limit=1),
                dict(kind="MKT", outside_rth=True), dict(kind="XYZ"), dict(tif="IOC"), dict(side="short")]:
        args = {"side": "buy", "qty": 1, "kind": "MKT", **bad}
        with pytest.raises(ValueError):
            data.submit_order(s, "SPY", **args)
    assert len(ib.placed) == 4, "bad orders are never sent"
    live = FakeIB("U999")
    with pytest.raises(PermissionError):
        data.submit_order(session(live), "SPY", "buy", 1, "LMT", limit=1.0)
    assert not live.placed


def test_trading_hours():
    spans = data.parse_hours("20261204:0930-20261204:1600;20261205:CLOSED;20261207:0930-20261207:1600", "US/Eastern")
    assert spans[0] == (pd.Timestamp("2026-12-04 09:30", tz=NY), pd.Timestamp("2026-12-04 16:00", tz=NY))
    assert len(spans) == 2 and data.parse_hours("", "") == []


def test_settings_connection():
    import settings
    c = settings.connection({"ib": {"host": "", "port": "x", "client_id": "5", "account": " du1 "}})
    assert c == {"host": "127.0.0.1", "port": 7497, "client_id": 5, "account": "DU1"}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
