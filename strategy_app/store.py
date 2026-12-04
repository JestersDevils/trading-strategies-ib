"""Market data store: keeps Interactive Brokers bars in Parquet files, read and written with DuckDB, so each bar is downloaded once.

    get_bars(...)   bars from the files plus whatever is missing from IB (falls back to IB alone)

IB's prices are adjusted for splits (daily bars also for dividends), so old prices change when one happens. Every download
therefore re-fetches a few stored days; if they no longer match, that symbol's stored bars are replaced.
There is one file per symbol, timeframe and feed. The dates it covers are kept inside the file, so bars and dates always match.
To query the files yourself:  duckdb.sql("SELECT * FROM 'strategy_app/market_data/*.parquet'")
"""
from __future__ import annotations

import os
import re
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import data as alp
import settings

COLS = ["open", "high", "low", "close", "volume"]
EMPTY = pd.DataFrame(columns=COLS, index=pd.DatetimeIndex([], tz=alp.NY, name="timestamp"), dtype=float)
last_error = ""                                  # why the files were not used last time, if it was not


def enabled() -> bool:
    return settings.load()["storage"]["enabled"].lower() == "true"


def folder() -> Path:
    custom = settings.load()["storage"]["folder"]
    return Path(custom) if custom else Path(__file__).resolve().parent / "market_data"


def path_for(key) -> Path:
    symbol, tf, feed = key
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9.]{0,19}", symbol):       # it becomes a file name
        raise OSError(f"'{symbol}' can't be used as a file name")
    return folder() / f"{symbol}_{tf.replace(' ', '')}_{feed}.parquet"


@contextmanager
def locked(path: Path):
    """One writer per file. The system releases the lock if the program stops."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_suffix(".lock"), "a+b") as f:
        if os.name == "nt":
            import msvcrt
            for wait in range(1200):                               # up to 2 minutes
                try:
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if wait == 1199:
                        raise
                    time.sleep(0.1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def settled(tf: str, now: datetime) -> datetime:
    """Bars that start before this are finished and safe to keep."""
    if alp.is_intraday(tf):
        return now - alp.bar_duration(tf) - timedelta(minutes=30)
    today = pd.Timestamp(now).tz_convert(alp.NY).normalize()
    return (today - pd.Timedelta(days=7 if tf == "1 Week" else 0)).to_pydatetime()


def quoted(path) -> str:
    return "'" + str(path).replace("\\", "/").replace("'", "''") + "'"


def read_info(path: Path) -> dict | None:
    """{symbol, timeframe, feed, start, end, updated}, or None if there is no usable file."""
    import duckdb
    if not path.exists():
        return None
    try:
        with duckdb.connect() as db:
            rows = db.execute(f"SELECT key, value FROM parquet_kv_metadata({quoted(path)})").fetchall()
        info = {bytes(k).decode(): bytes(v).decode() for k, v in rows}
        return {**info, **{k: datetime.fromisoformat(info[k]) for k in ("start", "end", "updated")}}
    except (duckdb.Error, KeyError, ValueError):                   # damaged: it is downloaded again
        return None


def read(path: Path, start=None, end=None) -> pd.DataFrame:
    import duckdb
    utc = [None if t is None else pd.Timestamp(t).tz_convert("UTC").tz_localize(None).to_pydatetime() for t in (start, end)]
    with duckdb.connect() as db:
        df = db.execute(f"SELECT * FROM read_parquet({quoted(path)}) WHERE ts >= coalesce(?, '-infinity'::TIMESTAMP) "
                        "AND ts <= coalesce(?, 'infinity'::TIMESTAMP) ORDER BY ts", utc).df()
    df.index = pd.DatetimeIndex(df.pop("ts"), name="timestamp").tz_localize("UTC").tz_convert(alp.NY)
    return df.astype(float)


def write(path: Path, key, df: pd.DataFrame, start, end) -> None:
    """Replace the whole file in one step, so a crash can't leave half a file."""
    import duckdb
    out = df[COLS].astype(float).copy()
    out.insert(0, "ts", df.index.tz_convert("UTC").tz_localize(None).astype("datetime64[us]"))
    info = dict(zip(("symbol", "timeframe", "feed"), key), start=start.astimezone(timezone.utc).isoformat(),
                end=end.astimezone(timezone.utc).isoformat(), updated=datetime.now(timezone.utc).isoformat())
    meta = ", ".join(f"'{k}': '{v}'" for k, v in info.items())
    tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    try:
        with duckdb.connect() as db:
            db.register("bars", out.reset_index(drop=True))
            db.execute(f"COPY (SELECT * FROM bars ORDER BY ts) TO {quoted(tmp)} "
                       f"(FORMAT parquet, COMPRESSION zstd, KV_METADATA {{{meta}}})")
        for attempt in range(50):                                  # Windows can't replace a file being read
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 49:
                    raise
                time.sleep(0.1)
    finally:
        tmp.unlink(missing_ok=True)


def changed(stored: pd.DataFrame, new: pd.DataFrame) -> bool:
    both = stored.index.intersection(new.index)
    if len(both) < len(stored):                  # bars vanished, or the two don't line up
        return True
    a, b = stored.loc[both, "close"].to_numpy(), new.loc[both, "close"].to_numpy()
    return bool((np.abs(a / b - 1) > 1e-6).any())


def _sync(path, key, fetch, start, end, now) -> pd.DataFrame:
    tf = key[1]
    keep_before = settled(tf, now)
    info = read_info(path)
    cov = (info["start"], info["end"]) if info else None
    if cov and cov[0] <= start and end <= cov[1]:
        return read(path, start, end)                                   # nothing to download

    overlap = timedelta(days={"1 Day": 10, "1 Week": 35}.get(tf, 5))
    fresh = None
    if cov:
        back = max(cov[0], cov[1] - overlap)
        fresh = fetch(back, max(end, cov[1]))
        old = read(path, back, cov[1])
        if changed(old, fresh):                                              # split, dividend or correction
            start_all, end_all, cov = min(start, cov[0]), max(end, cov[1]), None
        elif start < cov[0]:
            older = fetch(start, cov[0])
            fresh = pd.concat([older[older.index < cov[0]], fresh])
    if not cov:
        if fresh is None:
            start_all, end_all = start, end
        fresh = fetch(start_all, end_all)
    if fresh.empty and not cov:
        return fresh                                                         # unknown symbol: remember nothing
    begin = min(start, cov[0]) if cov else start_all
    stop = max(cov[1], min(end, keep_before)) if cov else min(end_all, keep_before)
    if stop > begin:
        keep = fresh[(fresh.index <= stop) & (fresh.index < keep_before)]
        have = read(path) if cov else EMPTY
        both = pd.concat([have, keep]) if len(have) else keep
        write(path, key, both[~both.index.duplicated(keep="last")].sort_index(), begin, stop)
    stored = read(path, start, end) if stop > begin else EMPTY
    new = fresh[(fresh.index >= start) & (fresh.index <= end)]
    out = pd.concat([stored, new]) if len(stored) else new
    return out[~out.index.duplicated(keep="last")].sort_index()


def get_bars(client, symbol, tf, start, end=None, feed=alp.FEED, regular_hours=True, fetch=None) -> pd.DataFrame:
    """Same result as data.fetch_bars, using the stored files where possible."""
    global last_error
    now = datetime.now(timezone.utc)
    end = end or now

    def download(a, b):
        return alp.fetch_bars(client, symbol, tf, a, b, feed, False)
    fetch = fetch or download
    df = None
    if enabled():
        try:
            import duckdb
            errors = (duckdb.Error, OSError)
        except ImportError as e:
            last_error = f"duckdb is not installed ({e})"
            errors = None
        if errors:
            try:
                key = (symbol.upper(), tf, feed)
                path = path_for(key)
                with locked(path):
                    df = _sync(path, key, fetch, start, end, now)
                last_error = ""
            except errors as e:                  # the app keeps working without the files
                last_error = str(e).strip().splitlines()[0][:200]
                df = None
    if df is None:
        df = fetch(start, end)
    return alp.regular_only(df, tf) if regular_hours else df


def summary() -> pd.DataFrame:
    rows = []
    for path in sorted(folder().glob("*.parquet")):
        info = read_info(path)
        if info:
            bars = read(path)
            rows.append([info["symbol"], info["timeframe"], info["feed"], len(bars), bars.index.min(), bars.index.max(),
                         info["updated"], round(path.stat().st_size / 1e6, 2)])
    df = pd.DataFrame(rows, columns=["Symbol", "Timeframe", "Feed", "Bars", "First bar", "Last bar", "Updated", "Size MB"])
    for c in ("First bar", "Last bar", "Updated"):
        df[c] = pd.to_datetime(df[c], utc=True).dt.tz_convert(alp.NY)
    return df


def delete(symbol: str) -> None:
    for path in folder().glob("*.parquet"):
        if path.name.rsplit("_", 2)[0] == symbol.upper():
            with locked(path):
                path.unlink(missing_ok=True)
