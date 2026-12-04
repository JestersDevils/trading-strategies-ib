"""Market-data store checks with made-up prices, in a temporary folder.

Run:  python strategy_app/tests/test_store.py   (or pytest)
"""
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import store   # noqa: E402

SYM = "ZZTEST.STORE"
NOW = datetime.now(timezone.utc).replace(microsecond=0)


class Fake:
    """Stands in for Interactive Brokers: one bar per 30 minutes, and records what was asked for."""

    def __init__(self):
        self.calls, self.factor = [], 1.0

    def __call__(self, a, b):
        self.calls.append((a, b))
        ix = pd.date_range("2024-01-01", NOW.replace(tzinfo=None), freq="30min", tz="UTC").tz_convert("America/New_York")
        px = 100 + np.sin(np.arange(len(ix)) / 50)
        df = pd.DataFrame({k: px * self.factor for k in ("open", "high", "low", "close")}, index=ix)
        df["volume"] = 1.0
        return df[(df.index >= a) & (df.index <= b)]


def get(f, a, b):
    got = store.get_bars(None, SYM, "30 Min", a, b, "ib", False, fetch=f)
    assert store.last_error == "", store.last_error
    want = Fake()
    want.factor = f.factor
    pd.testing.assert_frame_equal(got, want(a, b), check_names=False, check_freq=False, check_index_type=False)
    return got


def test_store():
    store.delete(SYM)
    try:
        f, day = Fake(), timedelta(days=1)
        get(f, NOW - 60 * day, NOW - 20 * day)
        assert len(f.calls) == 1
        get(f, NOW - 50 * day, NOW - 25 * day)
        assert len(f.calls) == 1, "data already stored must not be downloaded again"
        get(f, NOW - 90 * day, NOW - 20 * day)                      # older dates
        assert sum((b - a).days for a, b in f.calls[1:]) <= 36, "only the missing part and a short overlap"
        get(f, NOW - 90 * day, NOW)                                 # newer dates, up to a bar still forming
        last = store.summary()["Last bar"].max()
        assert last < NOW - timedelta(minutes=60), "unfinished bars must not be stored"
        get(f, NOW - 90 * day, NOW)
        f.factor = 0.5                                              # a 2-for-1 split changes every old price
        get(f, NOW - 30 * day, NOW)
        get(f, NOW - 90 * day, NOW - 30 * day)                      # older stored bars were replaced too
        path = store.path_for((SYM, "30 Min", "ib"))
        path.write_bytes(b"damaged")                                # a broken file is downloaded again
        get(f, NOW - 30 * day, NOW)
        assert store.read_info(path) is not None
        store.delete(SYM)
        assert not path.exists()
    finally:
        store.delete(SYM)


def test_bad_names_never_touch_files():
    for bad in ("../X", "A/B", "A\\B", "C:X", ""):
        try:
            store.path_for((bad, "1 Day", "ib"))
        except OSError:
            continue
        raise AssertionError(bad)


def test_two_writers_wait_for_each_other():
    from concurrent.futures import ThreadPoolExecutor
    day = timedelta(days=1)
    try:
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(lambda n: get(Fake(), NOW - n * day, NOW - 5 * day), (10, 40, 20, 60, 30, 50)))
        assert len(get(Fake(), NOW - 60 * day, NOW)) > 0
    finally:
        store.delete(SYM)


def test_app_works_without_storage():
    real, f = store.locked, Fake()

    def down(path):
        raise PermissionError("disk is off")
    store.locked = down
    try:
        got = store.get_bars(None, SYM, "30 Min", NOW - timedelta(days=3), NOW, "ib", False, fetch=f)
        assert len(got) and "off" in store.last_error
    finally:
        store.locked, store.last_error = real, ""


TMP = tempfile.mkdtemp(prefix="strategy_lab_test_")
store.folder = lambda: Path(TMP)                 # never touch the real stored data

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
