"""Bluetooth access to the Hilo cuff.

Only two writes ever happen implicitly: enabling and disabling notifications on the
measurement characteristic. Enabling it is what starts inflation. The firmware-update
characteristic is never written.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ppgwb.devices.hilo_cuff.protocol import (
    INFO_CHARS,
    MEASUREMENT,
    NAME_PREFIX,
    RESULT_TIMEOUT_S,
    STATUS,
    STATUS_OK,
    parse_result,
)

SCAN_TIMEOUT_S = 30.0
Log = Callable[[str], None]


def _quiet(_: str) -> None:
    pass


@dataclass
class CuffMeasurement:
    t_unix: float  # end of the measurement, Unix time (UTC)
    values: dict[str, int]  # sys, dia, map, hr
    status: int | None
    ok: bool
    raw_hex: str
    info: dict[str, Any]


async def find_cuff(timeout: float = SCAN_TIMEOUT_S, address: str | None = None):
    from bleak import BleakScanner

    if address:
        dev = await BleakScanner.find_device_by_address(address, timeout=timeout)
        if dev:
            return dev
    return await BleakScanner.find_device_by_filter(
        lambda d, ad: (ad.local_name or d.name or "").upper().startswith(NAME_PREFIX),
        timeout=timeout,
    )


async def read_info(client) -> dict[str, Any]:
    info: dict[str, Any] = {}
    for key, uuid in INFO_CHARS.items():
        try:
            b = bytes(await client.read_gatt_char(uuid))
            info[key] = b[0] if key == "battery_pct" else b.decode(errors="replace").strip("\x00 ")
        except Exception:
            info[key] = None
    return info


async def measure(client, info: dict[str, Any] | None = None, log: Log = _quiet) -> CuffMeasurement:
    """Trigger one measurement (this inflates the cuff) and return the result."""
    if info is None:
        info = await read_info(client)
    loop = asyncio.get_running_loop()
    got: asyncio.Future[bytes] = loop.create_future()

    def on_meas(_char, data: bytearray) -> None:
        if not got.done():
            got.set_result(bytes(data))

    await client.start_notify(MEASUREMENT, on_meas)  # <- starts inflation
    log("inflating - sit still, arm relaxed at heart height, do not talk")
    try:
        data = await asyncio.wait_for(got, RESULT_TIMEOUT_S)
    finally:
        try:
            await client.stop_notify(MEASUREMENT)
        except Exception:
            pass
    values = parse_result(data)
    try:
        status = (await client.read_gatt_char(STATUS))[0]
    except Exception:
        status = None
    ok = status == STATUS_OK
    return CuffMeasurement(
        t_unix=time.time(), values=values, status=status, ok=ok, raw_hex=data.hex(), info=info
    )
