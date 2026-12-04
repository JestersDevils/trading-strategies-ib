"""Saves what is chosen in the app, so it is still there next time.

One readable JSON file per strategy (and per combined pair) in strategy_app/strategy_settings/, plus last_used.json, which
remembers which strategy was open. The IB connection is never written here: it stays in settings.toml.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
import uuid
from datetime import date
from pathlib import Path

FOLDER = Path(__file__).resolve().parent / "strategy_settings"
NEVER = {"ib_host", "ib_port", "ib_client_id", "ib_account", "live_place", "live_sync"}       # keys, and switches that can send orders
last_error = ""


def path_for(name: str) -> Path:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()
    return FOLDER / f"{slug}.json"


def stamp(path: Path):
    """Changes whenever the file is saved."""
    try:
        s = path.stat()
        return s.st_mtime_ns, s.st_size
    except OSError:
        return None


def parse(path: Path) -> dict:
    values = json.loads(path.read_text(encoding="utf-8-sig"))["settings"]
    if not isinstance(values, dict):
        raise ValueError("settings must be a list of names and values")
    return values


def read(path: Path) -> dict:
    """Saved values, or {} if there is no usable file. A damaged file is kept aside as .broken."""
    global last_error
    try:
        return parse(path)
    except FileNotFoundError:
        return {}
    except (ValueError, KeyError, TypeError) as e:
        last_error = f"{path.name} could not be read, so defaults are used. The old file is kept as {path.name}.broken ({e})"
        try:
            os.replace(path, path.with_name(path.name + ".broken"))
        except OSError:
            pass
    except OSError as e:
        last_error = f"Could not open {path.name}: {e}"
    return {}


def update(path: Path, name: str, changes: dict, drop=(), base=None) -> None:
    """Change only these values, so two browser tabs don't undo each other. The file is replaced in one step."""
    global last_error
    values = {**(read(path) or base or {}), **{k: encode(v) for k, v in changes.items() if k not in NEVER}}
    for k in drop:
        values.pop(k, None)
    tmp = path.with_name(f"{path.stem}.{uuid.uuid4().hex}.tmp")
    try:
        FOLDER.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps({"strategy": name, "settings": values}, indent=2, ensure_ascii=False), encoding="utf-8")
        for attempt in range(20):                                  # Windows can't replace a file being read
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.05)
    except OSError as e:                                           # the app keeps working without saving
        last_error = f"Settings were not saved: {e}"
    finally:
        tmp.unlink(missing_ok=True)


def encode(v):
    return v.isoformat() if isinstance(v, date) else v


def clean(saved, default, choices=None, low=None, high=None):
    """A saved value made safe to show: the right type, a real choice, inside the limits. Otherwise the default."""
    try:
        if saved is None:
            return default
        if choices is not None:
            return saved if saved in choices else default
        if isinstance(default, bool):
            return saved if isinstance(saved, bool) else default
        if isinstance(default, date):
            v = date.fromisoformat(saved) if isinstance(saved, str) else saved
        elif isinstance(default, (int, float)):
            if isinstance(saved, bool):
                return default
            v = type(default)(saved)
            if not math.isfinite(v):
                return default
        else:
            return saved if isinstance(saved, str) else default
        if low is not None:
            v = max(v, low)
        return min(v, high) if high is not None else v
    except (TypeError, ValueError, OverflowError):
        return default


class Profile:
    """Links widgets to one file. `state` is Streamlit's session state.

    opened name changes -> save the old strategy's values, then let the new strategy's values fill the widgets.
    Streamlit forgets widgets that are not on screen; `prep` puts their values back from the file's copy."""

    def __init__(self, state, slot: str, carry=()):
        self.ss, self.slot, self.carry = state, slot, set(carry)
        self.mem = state.setdefault(f"profile::{slot}", {"name": None, "values": {}, "seen": {}, "stamp": None})
        self.problem = ""

    def open(self, name: str, start: dict | None = None) -> None:
        if self.mem["name"] == name:
            self.reload()
            return self.flush()
        self.flush()
        path = path_for(name)
        when = stamp(path)
        values = read(path)
        for key in set(self.mem["seen"]) | (self.carry & set(values)):
            follows = values and self.mem["seen"].get(key, (None, False))[1]        # e.g. "To" = today
            if key not in self.carry or key in values or follows:
                self.ss.pop(key, None)
        self.mem.update(name=name, values=values or dict(start or {}), seen={}, fresh=not values, stamp=when, bad=None)

    def changed_on_disk(self) -> bool:
        """Somebody saved the file since we last read or wrote it."""
        return bool(self.mem["name"]) and stamp(path_for(self.mem["name"])) not in (None, self.mem["stamp"])

    def reload(self) -> None:
        """Take in edits made to the file while the app is running. A value that can't be used is ignored and reported."""
        mem = self.mem
        if not self.changed_on_disk():
            self.problem = mem.get("bad") or ""
            return
        path = path_for(mem["name"])
        when = stamp(path)
        try:
            disk = parse(path)
        except OSError as e:                                       # the editor is still saving: try again shortly
            self.problem = f"Could not open {path.name}: {e}"
            return
        except (ValueError, KeyError, TypeError) as e:             # maybe half saved: keep what we have, look again later
            mem.update(bad=f"{path.name} has a mistake in it, so the app keeps the settings it had: {e}", stamp=when)
            self.problem = mem["bad"]
            return
        bad = []
        for key in set(disk) | set(mem["values"]):
            old, new = mem["values"].get(key), disk.get(key)
            if key in NEVER or old == new:
                continue
            if key not in mem["seen"]:                             # not on screen now: checked when it is shown
                mem["values"][key] = new
                continue
            default, auto, choices, low, high = mem["seen"][key]
            v = clean(new, default, choices, low, high)
            if new is not None and (encode(v) != new or isinstance(new, bool) != isinstance(default, bool)):
                bad.append(key.split("::")[-1])
                continue
            if key in self.ss and encode(self.ss[key]) != (encode(default) if old is None else old):
                continue                                           # also just changed on screen: that one wins
            mem["values"][key] = encode(v)
            self.ss[key] = v
        mem.update(stamp=when, bad=f"{path.name}: these values can't be used, so the app kept the old ones: "
                                   f"{', '.join(sorted(bad))}" if bad else None)
        self.problem = mem["bad"] or ""

    def prep(self, key, default, choices=None, low=None, high=None, auto=False):
        """Call just before the widget. auto=True: while untouched, the value follows the default (e.g. today's date)."""
        seen = self.mem["seen"]
        if key not in self.ss:
            self.ss[key] = clean(self.mem["values"].get(key), default, choices, low, high)
        elif auto and key in seen and self.ss[key] == seen[key][0]:
            self.ss[key] = default
        seen[key] = (default, auto, choices, low, high)

    def flush(self) -> None:
        mem = self.mem
        if mem["name"] is None:
            return
        now = {k: encode(self.ss[k]) for k in mem["seen"] if k in self.ss}
        drop = [k for k, v in now.items() if mem["seen"][k][1] and v == encode(mem["seen"][k][0])]
        keep = {k: v for k, v in now.items() if k not in drop}
        changes = {k: v for k, v in keep.items() if k not in mem["values"] or mem["values"][k] != v}
        if mem.pop("fresh", False):
            changes = {**mem["values"], **changes}
        gone = [k for k in drop if k in mem["values"]]
        if changes or gone:
            base = mem["values"]
            mem["values"] = {k: v for k, v in {**mem["values"], **changes}.items() if k not in gone}
            update(path_for(mem["name"]), mem["name"], changes, gone, base)
            mem.update(stamp=stamp(path_for(mem["name"])), bad=None)

    def reset(self) -> None:
        """Forget this strategy's saved values and go back to the defaults (symbol and dates stay)."""
        global last_error
        for key in self.mem["seen"]:
            if key not in self.carry:
                self.ss.pop(key, None)
        try:
            path_for(self.mem["name"]).unlink(missing_ok=True)
        except OSError as e:
            last_error = f"Could not delete the settings file: {e}"
        self.mem.update(values={}, seen={}, stamp=None, bad=None)
