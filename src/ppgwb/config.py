"""User configuration: ``~/.config/ppgwb/config.toml`` (or ``$PPGWB_CONFIG``).

Example::

    db = "~/ppg-data/ppgwb.sqlite"

    [devices.hilo_band]
    address = "AA:BB:CC:DD:EE:FF"

Device addresses identify your hardware: keep this file out of version control.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any


def config_path() -> Path:
    env = os.environ.get("PPGWB_CONFIG")
    if env:
        return Path(env).expanduser()
    base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "ppgwb" / "config.toml"


def load_config() -> dict[str, Any]:
    p = config_path()
    if not p.exists():
        return {}
    with p.open("rb") as f:
        return tomllib.load(f)


def device_options(cfg: dict[str, Any], device: str) -> dict[str, Any]:
    return dict(cfg.get("devices", {}).get(device, {}))
