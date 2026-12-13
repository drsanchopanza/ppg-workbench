"""Paired band + cuff session: a PPG recording and a reference measurement at the same time.

Mirrors the manufacturer's calibration routine: the band records (trigger part 2) while the
cuff measures, so each PPG recording has a near-simultaneous reference value. Wear the band on
one wrist and the cuff on the *other* upper arm - on the same arm the inflation cuts off the
PPG.

This couples two BLE devices. Clients are anything matching bleak's ``BleakClient`` (tests pass
fakes). Nothing is written to either device beyond what the band/cuff modules already do; no
calibration on the band is changed.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field

from ppgwb.devices.base import RawRecording, ReferenceValue
from ppgwb.devices.hilo_band import ble as band_ble
from ppgwb.devices.hilo_band.reader import measurements_to_raw
from ppgwb.devices.hilo_cuff import ble as cuff_ble
from ppgwb.devices.hilo_cuff.reader import measurement_to_reference

Log = Callable[[str], None]


def _quiet(_: str) -> None:
    pass


@dataclass
class PairedResult:
    recordings: list[RawRecording] = field(default_factory=list)
    references: list[ReferenceValue] = field(default_factory=list)
    status: dict[str, dict] = field(default_factory=dict)  # device -> info at connection time


async def one_pair(
    band_client,
    cuff_client,
    part: int = 2,
    log: Log = _quiet,
    cuff_info: dict | None = None,
    tag: str | None = None,
) -> PairedResult:
    """Run one band recording and one cuff measurement concurrently.

    ``tag`` is a short, free-text local context label (e.g. ``rest``, ``post-walk``) stored in
    the metadata; it helps explain reference-value variation later. Keep it free of personal data.
    """
    session_id = f"paired:{int(asyncio.get_running_loop().time())}"
    meta = {"session": session_id}
    if tag:
        meta["tag"] = tag
    band_task = asyncio.create_task(band_ble.trigger_measurement(band_client, part, log))
    cuff_task = asyncio.create_task(cuff_ble.measure(cuff_client, cuff_info, log))
    band_res, cuff_m = await asyncio.gather(band_task, cuff_task)
    recs = measurements_to_raw(band_res.measurements, "paired", {**meta, **band_res.info})
    ref = measurement_to_reference(cuff_m)
    if tag:
        ref.meta["tag"] = tag
    ok = ref.meta.get("ok", True)
    vals = ref.values
    log(
        f"  cuff: {vals.get('sys', '?'):.0f}/{vals.get('dia', '?'):.0f} mmHg "
        f"{'ok' if ok else 'FAILED - will be excluded'}; band: {len(recs)} channel(s)"
        if ok and "sys" in vals
        else f"  cuff: FAILED ({cuff_m.status}) - will be excluded; band: {len(recs)} channel(s)"
    )
    return PairedResult(recordings=recs, references=[ref])


async def paired_session(
    band_address: str,
    count: int = 3,
    pause: float = 30.0,
    part: int = 2,
    log: Log = _quiet,
    cuff_address: str | None = None,
    tag: str | None = None,
) -> PairedResult:
    """Connect to band and cuff and run ``count`` paired measurements with a pause between them.

    ``pause`` is the recovery time between inflations (seconds). ``tag`` is an optional local
    context label stored with each pair (see :func:`one_pair`).
    """
    from bleak import BleakClient

    if pause < 10:
        raise ValueError("pause must be at least 10 s (vascular recovery between inflations)")
    cuff_dev = await cuff_ble.find_cuff(address=cuff_address)
    if cuff_dev is None:
        raise RuntimeError("cuff not found - switched on, in range, phone Bluetooth off?")
    result = PairedResult()
    band_client = await band_ble.connect(band_address)
    async with band_client, BleakClient(cuff_dev, timeout=20) as cuff_client:
        cuff_info = await cuff_ble.read_info(cuff_client)
        band_info = await band_ble.device_info(band_client)
        result.status = {"hilo_band": band_info, "hilo_cuff": cuff_info}
        log(
            f"band battery {band_info['battery_pct']} %, "
            f"cuff battery {cuff_info.get('battery_pct')} %"
        )
        for k in range(count):
            if k:
                log(f"pause {pause:.0f} s")
                await asyncio.sleep(pause)
            log(f"paired measurement {k + 1}/{count} - keep the arm with the band still")
            one = await one_pair(band_client, cuff_client, part, log, cuff_info, tag=tag)
            result.recordings += one.recordings
            result.references += one.references
    return result
