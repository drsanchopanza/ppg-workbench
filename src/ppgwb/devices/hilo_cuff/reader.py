"""Device reader for the Hilo cuff (registry name ``hilo_cuff``), a reference device."""

from __future__ import annotations

import asyncio
from typing import Any

from ppgwb.devices.base import DeviceReader, ReferenceValue
from ppgwb.devices.hilo_cuff import ble
from ppgwb.devices.hilo_cuff.protocol import ERRORS
from ppgwb.devices.registry import register


def measurement_to_reference(m: ble.CuffMeasurement) -> ReferenceValue:
    return ReferenceValue(
        device="hilo_cuff",
        t_unix=m.t_unix,
        values={k: float(v) for k, v in m.values.items()},
        meta={
            "status": m.status,
            "ok": m.ok,
            "raw_hex": m.raw_hex,
            "serial": m.info.get("serial"),
            "firmware": m.info.get("firmware"),
        },
    )


@register
class HiloCuffReader(DeviceReader):
    """Trigger oscillometric reference measurement(s) over BLE.

    Options for :meth:`read`:
      address  BLE address of the cuff (optional; otherwise discovered by name)
      count    number of measurements (default 1)
      pause    seconds between measurements (default 10, minimum 10 for vascular recovery)
      scan     scan timeout in seconds (default 30)
      status_sink  optional ``status_sink(device, info)``, called once per connection with
               the battery level (``battery_pct``) and firmware
      confirm  callable returning bool, asked once before the first inflation (default: proceed)
      log      callable for progress messages
    """

    name = "hilo_cuff"
    description = "Hilo cuff: trigger oscillometric reference measurement(s) over BLE"
    kind = "reference"

    @classmethod
    def matches_advertisement(cls, name: str, service_uuids: list[str]) -> bool:
        from ppgwb.devices.hilo_cuff.protocol import is_cuff_advertisement

        return is_cuff_advertisement(name, service_uuids)

    async def read(self, **options: Any) -> list[ReferenceValue]:
        log = options.get("log") or (lambda _: None)
        count = int(options.get("count", 1))
        pause = float(options.get("pause", 10))
        if pause < 10:
            raise ValueError("pause must be at least 10 s (vascular recovery between inflations)")
        from bleak import BleakClient

        dev = await ble.find_cuff(
            float(options.get("scan", ble.SCAN_TIMEOUT_S)), options.get("address")
        )
        if dev is None:
            raise RuntimeError("cuff not found - switched on, in range, phone Bluetooth off?")
        log(f"found cuff {getattr(dev, 'address', '')}")
        out: list[ReferenceValue] = []
        async with BleakClient(dev, timeout=20) as client:
            info = await ble.read_info(client)
            log("info: " + ", ".join(f"{k}={v}" for k, v in info.items()))
            status_sink = options.get("status_sink")
            if status_sink is not None:
                status_sink(self.name, info)
            confirm = options.get("confirm")
            if confirm is not None and not confirm():
                log("cancelled, nothing started")
                return out
            for k in range(count):
                if k:
                    log(f"pause {pause:.0f} s, cuff deflated")
                    await asyncio.sleep(pause)
                log(f"measurement {k + 1}/{count}")
                m = await ble.measure(client, info, log)
                if m.ok:
                    v = m.values
                    log(f"{v['sys']}/{v['dia']} mmHg, MAP {v['map']}, pulse {v['hr']} (status OK)")
                else:
                    code = m.values["dia"]  # on error the first byte carries the error code
                    log(f"ERROR: {ERRORS.get(code, f'code {code}')} (status {m.status})")
                out.append(measurement_to_reference(m))
        return out
