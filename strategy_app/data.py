"""Interactive Brokers market data and paper-trading helpers (ib_async, through TWS or IB Gateway).

The app talks to TWS or IB Gateway running on this computer. Log in to your PAPER account there and turn on
the API (Configure > API > Settings > 'Enable ActiveX and Socket Clients'). The connection details come from
strategy_app/settings.toml; this module writes nothing to disk.

ib_async needs an asyncio event loop, but Streamlit runs the page in plain threads. So one background thread
owns the loop and the connection, and every call below is handed to that thread and waited for.
"""
from __future__ import annotations

import asyncio
import math
import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd

NY = "America/New_York"
FEED = "ib"                                         # part of the stored file names: IB bars are kept apart

TIMEFRAMES: dict[str, tuple[int, str]] = {
    "1 Min": (1, "min"),
    "5 Min": (5, "min"),
    "15 Min": (15, "min"),
    "30 Min": (30, "min"),
    "1 Hour": (1, "hour"),
    "4 Hour": (4, "hour"),
    "1 Day": (1, "day"),
    "1 Week": (1, "week"),
}
IB_BAR = {"1 Min": "1 min", "5 Min": "5 mins", "15 Min": "15 mins", "30 Min": "30 mins",
          "1 Hour": "1 hour", "4 Hour": "4 hours", "1 Day": "1 day", "1 Week": "1 week"}
# How much history one request asks for, inside IB's limits for each bar size.
CHUNK = {"1 Min": ("1 D", timedelta(days=1)), "5 Min": ("1 W", timedelta(days=7)),
         "15 Min": ("1 W", timedelta(days=7)), "30 Min": ("1 M", timedelta(days=28)),
         "1 Hour": ("1 M", timedelta(days=28)), "4 Hour": ("1 M", timedelta(days=28))}
DONE = {"Filled", "Cancelled", "ApiCancelled", "Inactive"}


def bar_duration(tf_label: str) -> timedelta:
    amount, unit = TIMEFRAMES[tf_label]
    return {"min": timedelta(minutes=amount), "hour": timedelta(hours=amount),
            "day": timedelta(days=amount), "week": timedelta(weeks=amount)}[unit]


def is_intraday(tf_label: str) -> bool:
    return TIMEFRAMES[tf_label][1] in ("min", "hour")


# --------------------------------------------------------------------------- connection
class Session:
    """One connection to TWS / IB Gateway, with its own event loop thread."""

    def __init__(self, host: str, port: int, client_id: int, account: str = ""):
        self.host, self.port, self.client_id, self.wanted_account = host, int(port), int(client_id), account
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True, name=f"ib-{client_id}")
        self.thread.start()
        self.ib = None
        self.contracts: dict[str, object] = {}
        self.hours: dict[str, tuple[str, list]] = {}
        self.lock = threading.Lock()

    def run(self, make, timeout: float = 120):
        """Run make() (a coroutine function) on the loop thread and wait for its result."""
        return asyncio.run_coroutine_threadsafe(make(), self.loop).result(timeout)

    def ensure(self) -> "Session":
        with self.lock:
            if self.ib is not None and self.ib.isConnected():
                return self

            async def go():
                from ib_async import IB
                ib = IB()
                await ib.connectAsync(self.host, self.port, clientId=self.client_id, timeout=10,
                                      account=self.wanted_account)
                return ib
            try:
                self.ib = self.run(go, 30)
            except Exception as e:
                self.ib = None
                raise ConnectionError(
                    f"Could not connect to TWS / IB Gateway at {self.host}:{self.port} (client id {self.client_id}). "
                    f"Is it running and logged in, with the API turned on? ({type(e).__name__}: {e})") from e
            return self

    @property
    def account(self) -> str:
        accounts = self.ib.managedAccounts()
        if self.wanted_account:
            if self.wanted_account not in accounts:
                raise ValueError(f"Account {self.wanted_account} is not in this login. It has: {', '.join(accounts)}")
            return self.wanted_account
        return accounts[0] if accounts else ""

    def contract(self, symbol: str):
        symbol = symbol.upper()
        if symbol not in self.contracts:
            async def go():
                from ib_async import Stock
                found = await self.ib.qualifyContractsAsync(Stock(symbol, "SMART", "USD"))
                return found[0] if found else None
            c = self.run(go)
            if c is None or not getattr(c, "conId", 0):
                raise ValueError(f"Interactive Brokers doesn't know the US stock '{symbol}'")
            self.contracts[symbol] = c
        return self.contracts[symbol]

    def close(self):
        if self.ib is not None:
            self.loop.call_soon_threadsafe(self.ib.disconnect)


_sessions: dict[tuple, Session] = {}
_sessions_lock = threading.Lock()


def connect(host: str = "127.0.0.1", port: int = 7497, client_id: int = 17, account: str = "") -> Session:
    """The shared connection for these details, connecting if needed."""
    key = (host, int(port), int(client_id), account)
    with _sessions_lock:
        sess = _sessions.get(key)
        if sess is None:
            for other_key, other in list(_sessions.items()):       # IB allows one connection per client id
                if other_key[2] == int(client_id):
                    other.close()
                    del _sessions[other_key]
            sess = _sessions[key] = Session(*key)
    return sess.ensure()


def is_paper(account: str) -> bool:
    """IB paper accounts start with D (DU... for individuals). Live accounts start with U."""
    return account.upper().startswith("D")


# --------------------------------------------------------------------------- market data
def _frame(bars, daily: bool) -> pd.DataFrame:
    if not bars:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"],
                            index=pd.DatetimeIndex([], tz=NY, name="timestamp"), dtype=float)
    rows = [(b.date, b.open, b.high, b.low, b.close, max(float(b.volume), 0.0)) for b in bars]
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    if daily:                                       # dates: label each day at midnight New York time
        idx = pd.DatetimeIndex(pd.to_datetime(df.pop("ts"))).tz_localize(NY)
    else:
        idx = pd.DatetimeIndex(pd.to_datetime(df.pop("ts"), utc=True)).tz_convert(NY)
    df.index = idx.rename("timestamp")
    df = df.astype(float)
    return df[~df.index.duplicated(keep="last")].sort_index()


def weekly(df: pd.DataFrame) -> pd.DataFrame:
    """Daily bars to weekly bars, each labelled on the Monday of its week."""
    if df.empty:
        return df
    monday = df.index.normalize() - pd.to_timedelta(df.index.day_of_week, unit="D")
    g = df.groupby(monday)
    out = pd.DataFrame({"open": g.open.first(), "high": g.high.max(), "low": g.low.min(),
                        "close": g.close.last(), "volume": g.volume.sum()})
    out.index = pd.DatetimeIndex(out.index, name="timestamp")
    return out


def fetch_bars(sess: Session, symbol: str, tf_label: str, start: datetime, end: datetime | None = None,
               feed: str = FEED, regular_hours: bool = True) -> pd.DataFrame:
    """Download bars and return a DataFrame indexed by New York time with open/high/low/close/volume.

    Intraday bars are IB's TRADES bars (adjusted for splits, not dividends). Daily and weekly bars are
    ADJUSTED_LAST (adjusted for splits and dividends); weekly bars are built from the daily ones."""
    sess.ensure()
    contract = sess.contract(symbol)
    now = datetime.now(timezone.utc)
    end = min(end or now, now)
    if not is_intraday(tf_label):
        years = max(1, math.ceil((now - start).days / 365.25 + 0.05))

        async def daily():                          # IB only adjusts a request that ends now
            return await sess.ib.reqHistoricalDataAsync(contract, "", f"{years} Y", "1 day", "ADJUSTED_LAST",
                                                        useRTH=True, formatDate=1, timeout=120)
        df = _frame(sess.run(daily, 180), daily=True)
        if tf_label == "1 Week":
            df = weekly(df)
        lo = pd.Timestamp(start).tz_convert(NY).normalize() - pd.Timedelta(days=6 if tf_label == "1 Week" else 0)
        return df[(df.index >= lo) & (df.index <= pd.Timestamp(end).tz_convert(NY))]

    duration, step = CHUNK[tf_label]

    async def first_trade():
        try:
            return await sess.ib.reqHeadTimeStampAsync(contract, "TRADES", useRTH=False, formatDate=2)
        except Exception:
            return None
    head = sess.run(first_trade)
    if isinstance(head, datetime):
        start = max(start, head if head.tzinfo else head.replace(tzinfo=timezone.utc))
    parts, cursor = [], end
    while cursor > start:
        async def chunk(at=cursor):
            return await sess.ib.reqHistoricalDataAsync(contract, at.astimezone(timezone.utc), duration,
                                                        IB_BAR[tf_label], "TRADES", useRTH=False, formatDate=2,
                                                        timeout=120)
        part = _frame(sess.run(chunk, 180), daily=False)
        if len(part):
            parts.append(part)
            cursor = min(part.index[0].tz_convert("UTC").to_pydatetime(), cursor - step)
        else:
            cursor -= step                              # a holiday week, or before the symbol's first trade
    df = pd.concat(parts) if parts else _frame([], False)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
    return regular_only(df, tf_label) if regular_hours else df


def regular_only(df: pd.DataFrame, tf_label: str) -> pd.DataFrame:
    if len(df) and is_intraday(tf_label):
        # Keep bars whose interval overlaps 9:30-16:00 ET (hourly bars are labelled 9:00, 10:00, ...).
        t = df.index.hour * 60 + df.index.minute
        dur = bar_duration(tf_label).total_seconds() / 60
        df = df[(t + dur > 9 * 60 + 30) & (t < 16 * 60)]
    return df


def drop_incomplete_last_bar(df: pd.DataFrame, tf_label: str, now: datetime | None = None) -> pd.DataFrame:
    """Signals are only computed on closed bars; drop the bar that is still forming."""
    if df.empty:
        return df
    now = now or datetime.now(timezone.utc)
    if is_intraday(tf_label):
        closes_at = df.index[-1] + bar_duration(tf_label)
        if closes_at.tz_convert("UTC") > now:
            return df.iloc[:-1]
    else:
        # A daily/weekly bar is complete only after the 16:00 New York close.
        last = df.index[-1].tz_convert(NY)
        now_ny = pd.Timestamp(now).tz_convert(NY)
        period_end = last.normalize() + (pd.Timedelta(days=4) if tf_label == "1 Week" else pd.Timedelta(0))
        if now_ny < period_end + pd.Timedelta(hours=16):
            return df.iloc[:-1]
    return df


# --------------------------------------------------------------------------- paper trading
def paper_account(sess: Session) -> str:
    """The account to trade, refusing anything that is not a paper account."""
    acct = sess.account
    if not is_paper(acct):
        raise PermissionError(f"Account {acct} is not a paper account. This app only trades paper accounts: log in to "
                              "TWS or IB Gateway with your paper trading login.")
    return acct


def account_summary(sess: Session) -> dict:
    sess.ensure()
    acct = sess.account

    async def go():
        return await sess.ib.accountSummaryAsync(acct)
    vals = {v.tag: v.value for v in sess.run(go) if v.account == acct and v.currency in ("USD", "BASE", "")}

    def num(tag):
        try:
            return float(vals.get(tag, "nan"))
        except ValueError:
            return float("nan")
    return {"Equity": num("NetLiquidation"), "Cash": num("TotalCashValue"), "Buying power": num("BuyingPower"),
            "Status": ("paper " if is_paper(acct) else "LIVE ") + acct}


def position_qty(sess: Session, symbol: str) -> float:
    sess.ensure()
    acct = sess.account

    async def go():
        return sess.ib.positions(acct)
    for p in sess.run(go):
        if p.contract.secType == "STK" and p.contract.symbol == symbol.upper():
            return float(p.position)
    return 0.0


def parse_hours(text: str, tz: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """IB's liquidHours, e.g. '20261204:0930-20261204:1600;20261205:CLOSED', as (open, close) times."""
    tz = {"US/Eastern": NY, "EST5EDT": NY, "EST": NY, "": NY}.get(tz or "", tz)
    spans = []
    for part in (text or "").split(";"):
        if "-" not in part or "CLOSED" in part:
            continue
        a, b = part.split("-", 1)
        try:
            spans.append((pd.Timestamp(datetime.strptime(a, "%Y%m%d:%H%M")).tz_localize(tz),
                          pd.Timestamp(datetime.strptime(b, "%Y%m%d:%H%M")).tz_localize(tz)))
        except ValueError:
            continue
    return spans


def market_is_open(sess: Session, symbol: str = "SPY") -> tuple[bool, str]:
    sess.ensure()
    symbol = symbol.upper()
    today = datetime.now(timezone.utc).date().isoformat()
    cached = sess.hours.get(symbol)
    if not cached or cached[0] != today:
        contract = sess.contract(symbol)

        async def go():
            return await sess.ib.reqContractDetailsAsync(contract)
        details = sess.run(go)
        spans = parse_hours(details[0].liquidHours, details[0].timeZoneId) if details else []
        sess.hours[symbol] = cached = (today, spans)
    now = pd.Timestamp.now(tz=NY)
    for a, b in cached[1]:
        if a <= now < b:
            return True, f"Market open - closes {b.tz_convert(NY):%a %b %d %H:%M} ET"
    nxt = [a for a, _ in cached[1] if a > now]
    return False, (f"Market closed - opens {min(nxt).tz_convert(NY):%a %b %d %H:%M} ET" if nxt else "Market closed")


def _order_view(trade) -> SimpleNamespace:
    said = [e for e in (getattr(trade, "log", None) or []) if getattr(e, "message", "")]
    return SimpleNamespace(id=str(trade.order.orderId), status=trade.orderStatus.status, trade=trade,
                           message=said[-1].message if said else "")


def _place(sess: Session, symbol: str, make_order):
    sess.ensure()
    acct = paper_account(sess)
    contract = sess.contract(symbol)

    async def go():
        trade = sess.ib.placeOrder(contract, make_order(acct))
        await asyncio.sleep(0.5)                      # let the first status arrive
        return trade
    return _order_view(sess.run(go))


def submit_market(sess: Session, symbol: str, qty: float, side: str):
    from ib_async import MarketOrder
    return _place(sess, symbol, lambda acct: MarketOrder("BUY" if side == "buy" else "SELL", qty, tif="DAY",
                                                         account=acct))


def submit_stop(sess: Session, symbol: str, qty: float, side: str, stop_price: float):
    """Stop-entry order (buy stop above / sell stop below the market), valid for the day."""
    from ib_async import StopOrder
    return _place(sess, symbol, lambda acct: StopOrder("BUY" if side == "buy" else "SELL", qty, stop_price,
                                                       tif="DAY", account=acct))


ORDER_TYPES = {"MKT": "Market", "LMT": "Limit", "STP": "Stop", "STP LMT": "Stop limit"}
TIFS = {"DAY": "Today only", "GTC": "Until cancelled"}


def order_problem(qty, kind: str, limit=None, stop=None, tif: str = "DAY", outside_rth: bool = False) -> str:
    """Why this order can't be sent, or '' if it can."""
    if kind not in ORDER_TYPES:
        return f"Unknown order type {kind}."
    if tif not in TIFS:
        return f"Unknown time in force {tif}."
    if not qty or qty <= 0 or float(qty) != int(qty):
        return "The quantity must be a whole number of shares above 0."
    if kind in ("LMT", "STP LMT") and not (limit and limit > 0):
        return "A limit order needs a limit price above 0."
    if kind in ("STP", "STP LMT") and not (stop and stop > 0):
        return "A stop order needs a stop price above 0."
    if outside_rth and kind != "LMT":
        return "Only limit orders can fill outside regular hours."
    return ""


def submit_order(sess: Session, symbol: str, side: str, qty: int, kind: str = "MKT", limit: float | None = None,
                 stop: float | None = None, tif: str = "DAY", outside_rth: bool = False):
    """Any of the four basic order types, on the paper account only."""
    problem = order_problem(qty, kind, limit, stop, tif, outside_rth)
    if problem:
        raise ValueError(problem)
    if side not in ("buy", "sell"):
        raise ValueError("Side must be buy or sell.")
    from ib_async import Order

    def make(acct):
        o = Order(action=side.upper(), totalQuantity=int(qty), orderType=kind, tif=tif, outsideRth=bool(outside_rth),
                  account=acct)
        if kind in ("LMT", "STP LMT"):
            o.lmtPrice = round(float(limit), 2)
        if kind in ("STP", "STP LMT"):
            o.auxPrice = round(float(stop), 2)
        return o
    return _place(sess, symbol, make)


def quote(sess: Session, symbol: str) -> dict:
    """Last trade price (from the newest 1-minute bar, with its time) and the previous day's close.

    Uses price history rather than live quotes, because history works without a live quote subscription."""
    sess.ensure()
    contract = sess.contract(symbol)

    async def go():
        mins = await sess.ib.reqHistoricalDataAsync(contract, "", "14400 S", "1 min", "TRADES", useRTH=False,
                                                    formatDate=2, timeout=20)
        days = await sess.ib.reqHistoricalDataAsync(contract, "", "5 D", "1 day", "TRADES", useRTH=True,
                                                    formatDate=1, timeout=20)
        return mins, days
    mins, days = sess.run(go, 45)
    today = pd.Timestamp.now(tz=NY).date()
    before = [b for b in days or [] if b.date < today]
    last = mins[-1] if mins else None
    return {"price": float(last.close) if last else float("nan"),
            "time": pd.Timestamp(last.date).tz_convert(NY) if last else None,
            "close": float(before[-1].close) if before else float("nan")}


def _price(v):
    return None if v is None or v != v or abs(v) > 1e300 else float(v)


def all_open_orders(sess: Session) -> pd.DataFrame:
    """Every working order in the account, including ones placed in TWS by hand."""
    sess.ensure()
    acct = sess.account

    async def go():
        return await sess.ib.reqAllOpenOrdersAsync()
    rows = []
    for t in sess.run(go):
        o = t.order
        if o.account not in ("", acct) or t.orderStatus.status in DONE:
            continue
        rows.append({"id": str(o.permId), "symbol": t.contract.symbol, "side": o.action.lower(),
                     "type": ORDER_TYPES.get(o.orderType, o.orderType), "qty": float(o.totalQuantity),
                     "filled": float(t.orderStatus.filled), "limit": _price(o.lmtPrice), "stop": _price(o.auxPrice),
                     "until": TIFS.get(o.tif, o.tif), "status": t.orderStatus.status,
                     "from": "this app" if o.clientId == sess.client_id else ("TWS" if o.clientId == 0 else f"client {o.clientId}")})
    return pd.DataFrame(rows, columns=["id", "symbol", "side", "type", "qty", "filled", "limit", "stop", "until",
                                       "status", "from"])


def cancel(sess: Session, perm_id: str) -> str:
    """Cancel one working order by its permanent id. Returns its status afterwards."""
    sess.ensure()

    async def go():
        for t in await sess.ib.reqAllOpenOrdersAsync():
            if str(t.order.permId) == str(perm_id):
                if t.orderStatus.status in DONE:
                    return t.orderStatus.status
                sess.ib.cancelOrder(t.order)
                await asyncio.sleep(1.0)
                return t.orderStatus.status
        return "not found (already filled or cancelled?)"
    return sess.run(go)


def portfolio(sess: Session) -> pd.DataFrame:
    sess.ensure()
    acct = sess.account

    async def go():
        return sess.ib.portfolio(acct)
    rows = [{"symbol": p.contract.symbol, "type": p.contract.secType, "shares": float(p.position),
             "avg cost": p.averageCost, "price": p.marketPrice, "value": p.marketValue,
             "unrealised P&L": p.unrealizedPNL} for p in sess.run(go) if p.position]
    return pd.DataFrame(rows, columns=["symbol", "type", "shares", "avg cost", "price", "value", "unrealised P&L"])


def cancel_order(sess: Session, order_id: str) -> None:
    try:
        sess.ensure()

        async def go():
            for t in sess.ib.trades():
                if str(t.order.orderId) == str(order_id) and t.orderStatus.status not in DONE:
                    sess.ib.cancelOrder(t.order)
                    await asyncio.sleep(0.3)
        sess.run(go)
    except Exception:
        pass                                          # already filled or cancelled


def open_orders(sess: Session, symbol: str, exclude: str | None = None) -> list:
    sess.ensure()
    acct = sess.account

    async def go():
        return await sess.ib.reqAllOpenOrdersAsync()
    return [_order_view(t) for t in sess.run(go)
            if t.contract.symbol == symbol.upper() and t.order.account in ("", acct)
            and t.orderStatus.status not in DONE and str(t.order.orderId) != str(exclude)]


def recent_orders(sess: Session, symbol: str, limit: int = 20) -> pd.DataFrame:
    sess.ensure()
    acct = sess.account

    async def go():
        done = await sess.ib.reqCompletedOrdersAsync(apiOnly=False)
        seen, out = set(), []
        for t in list(sess.ib.trades()) + list(done):
            key = t.order.permId or (t.order.clientId, t.order.orderId)
            if key in seen or t.contract.symbol != symbol.upper() or t.order.account not in ("", acct):
                continue
            seen.add(key)
            out.append(t)
        return out
    rows = []
    for t in sess.run(go):
        when = t.log[0].time if t.log else None
        rows.append({"submitted": pd.Timestamp(when).tz_convert(NY) if when else pd.NaT,
                     "side": t.order.action.lower(), "type": t.order.orderType, "qty": float(t.order.totalQuantity),
                     "filled": float(t.orderStatus.filled), "avg price": t.orderStatus.avgFillPrice or None,
                     "status": t.orderStatus.status})
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values("submitted", ascending=False, na_position="last").head(limit).reset_index(drop=True)
    return df
