"""Local settings file (strategy_app/settings.toml) holding the Interactive Brokers connection and app defaults.

settings.toml is git-ignored, so your account details never get committed. settings.example.toml is the
committed template. Values in settings.toml win over the IB_HOST / IB_PORT / IB_CLIENT_ID / IB_ACCOUNT
environment variables.
"""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

PATH = Path(__file__).resolve().parent / "settings.toml"

DEFAULTS = {
    "ib": {"host": "127.0.0.1", "port": "7497", "client_id": "17", "account": ""},
    "defaults": {"symbol": "SPY", "timeframe": "1 Day"},
    "storage": {"enabled": "true", "folder": ""},
}
ENV = {"host": "IB_HOST", "port": "IB_PORT", "client_id": "IB_CLIENT_ID", "account": "IB_ACCOUNT"}

TEMPLATE = '''# Strategy Lab (Interactive Brokers) settings. This file is git-ignored: it stays on this computer.
# Edit the values and save. The app picks up the changes within a few seconds.
#
# The app connects to TWS or IB Gateway running on this computer. Log in there with your PAPER trading
# login, then turn on the API: Configure > API > Settings > 'Enable ActiveX and Socket Clients'.
# The app refuses to place orders on any account that is not a paper account.

[ib]
# Where TWS / IB Gateway listens. Usually this computer.
host = "{host}"
# Paper trading: TWS 7497, IB Gateway 4002.  (Live 7496 / 4001 are not used: orders need a paper account.)
port = {port}
# Any number from 1 to 999 that no other program uses on the same TWS. Training uses this number + 1.
client_id = {client_id}
# Your paper account number (starts with DU). Empty = the first account in the login.
account = "{account}"

[defaults]
# What the app opens with
symbol = "{symbol}"
# One of: 1 Min, 5 Min, 15 Min, 30 Min, 1 Hour, 4 Hour, 1 Day, 1 Week
timeframe = "{timeframe}"

[storage]
# Keeps downloaded market data in Parquet files (read with DuckDB). Set to false to download every time instead.
enabled = {enabled}
# Where to keep the files. Empty = strategy_app/market_data
folder = "{folder}"
'''


def _escape(v: str) -> str:
    return str(v).replace("\\", "\\\\").replace('"', '\\"')


def _int(v, default: int) -> int:
    try:
        return int(str(v).strip())
    except ValueError:
        return default


def render(values: dict) -> str:
    flat = {**DEFAULTS["ib"], **values.get("ib", {}), **values["defaults"], **DEFAULTS["storage"],
            **values.get("storage", {})}
    flat["enabled"] = str(flat["enabled"]).lower()
    flat["port"] = _int(flat["port"], 7497)
    flat["client_id"] = _int(flat["client_id"], 17)
    return TEMPLATE.format(**{k: _escape(v) for k, v in flat.items()})


def load() -> dict:
    """Settings merged over defaults; environment variables fill in values the file leaves out."""
    data = {k: dict(v) for k, v in DEFAULTS.items()}
    error, given = None, set()
    if PATH.exists():
        try:
            parsed = tomllib.loads(PATH.read_text(encoding="utf-8-sig"))
            for section, vals in DEFAULTS.items():
                for key in vals:
                    if key in parsed.get(section, {}):
                        data[section][key] = str(parsed[section][key]).strip()
                        given.add((section, key))
        except (tomllib.TOMLDecodeError, UnicodeDecodeError, OSError) as e:
            error = f"Could not read {PATH.name}: {e}"
    for key, env in ENV.items():
        if (("ib", key) not in given or not data["ib"][key]) and os.environ.get(env):
            data["ib"][key] = os.environ[env]
    data["error"] = error
    return data


def connection(cfg: dict | None = None) -> dict:
    """The [ib] values ready for data.connect()."""
    ib = (cfg or load())["ib"]
    return {"host": ib["host"] or "127.0.0.1", "port": _int(ib["port"], 7497),
            "client_id": _int(ib["client_id"], 17), "account": ib["account"].strip().upper()}


def save(ib: dict, symbol: str, timeframe: str) -> Path:
    PATH.write_text(render({"ib": ib, "defaults": {"symbol": symbol, "timeframe": timeframe},
                            "storage": load()["storage"]}), encoding="utf-8")
    return PATH


def ensure_file() -> Path:
    """Create settings.toml from the template if it does not exist yet."""
    if not PATH.exists():
        PATH.write_text(render(DEFAULTS), encoding="utf-8")
    return PATH
