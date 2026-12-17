"""Configuration: config.json at the project root, with defaults for anything it leaves out.

    listen         where the GlobalQuake clients connect (the native protocol, port 38000)
    http           the dashboard and status API (port 8720)
    upstream       the public GlobalQuake server this proxy also listens to as a client
    engine         the detection engine (log_seconds: length of each station's log; picks use each
                   event's own copy, so 90 s is all GlobalQuake needs)
    inventory      FDSN station services used for coordinates, sensitivity and sensor type
    seedlink       the SeedLink servers to analyse (enabled by default, in priority order)
    raspberryshake RaspberryShake's CAPS service (all live vertical AM channels)
    phone          the VREM-S phone-node ingest (WebSocket, each phone = station VR.<code>.HNZ)
    e3ws           the single-station fast path: the E3WS sidecar and the candidate floor
    monitors       records kept per station for the clients' station monitors
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CONFIG = {
    "listen": {"host": "127.0.0.1", "port": 38000},
    "http": {"host": "127.0.0.1", "port": 8720},
    "upstream": {"host": "server.globalquake.net", "port": 38000, "enabled": True},
    "engine": {"log_seconds": 92.0, "store_minutes": 5.0, "threads": 1, "max_archived": 2000},
    "usgs": {"enabled": True, "min_magnitude": 1.5, "poll_seconds": 120.0, "max_age_hours": 48.0},
    "inventory": {"refresh_hours": 24.0, "sources": [{"url": "https://service.iris.edu/fdsnws/station/1/"}]},
    "seedlink": [],
    "raspberryshake": {"enabled": True, "url": "wss://data.raspberryshake.org/caps/", "streams_per_connection": 1500},
    "phone": {"enabled": True, "host": "0.0.0.0", "port": 8721},
    "e3ws": {"enabled": False, "url": "http://127.0.0.1:8799", "min_magnitude": 3.0,
             "max_wait_s": 8.0, "pick_wait_s": 5.0, "level": 1, "timeout_s": 20.0},
    "monitors": {"records_per_station": 12},
}


def deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: Path | None = None) -> dict:
    """The configuration with defaults filled in; a list item "enabled": false turns it off."""
    file = Path(path) if path else ROOT / "config.json"
    config = dict(DEFAULT_CONFIG)
    if file.exists():
        try:
            config = deep_merge(config, json.loads(file.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError) as e:
            print(f"[config] cannot read {file}: {e}; using the defaults", flush=True)
    config["_root"] = str(ROOT)
    config["_file"] = str(file)
    return config
