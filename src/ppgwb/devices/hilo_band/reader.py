"""Device reader for the Hilo band (registry name ``hilo_band``). Read-only."""

from __future__ import annotations

import asyncio
from itertools import groupby
from typing import Any

import numpy as np

from ppgwb.devices.base import DeviceReader, RawRecording
from ppgwb.devices.hilo_band import ble, pairing
from ppgwb.devices.hilo_band.protocol import Measurement
from ppgwb.devices.registry import register


def _meta(m: Measurement) -> dict[str, Any]:
    return {
        "complete": m.complete,
        "field_4": m.field_4,
        "field_8": m.field_8,
        "field_9": m.field_9,
        "trailer": m.trailer.hex(),
    }


def measurement_to_raw(m: Measurement) -> RawRecording:
    return RawRecording(
        device="hilo_band",
        t0_unix=float(m.timestamp),
        fs=float(m.sample_rate),
        samples=np.asarray(m.samples, dtype=np.int32),
        record_id=f"hilo_band:{m.timestamp}",
        meta=_meta(m),
    )


def measurements_to_raw(
    ms: list[Measurement], source: str, extra: dict[str, Any] | None = None
) -> list[RawRecording]:
    """Group measurements with identical start time into one multi-channel recording."""
    out = []
    ordered = sorted(ms, key=lambda m: m.timestamp)  # stable: keeps channel order
    for ts, grouped in groupby(ordered, key=lambda m: m.timestamp):
        group = list(grouped)
        n = min(len(m.samples) for m in group)
        rates = {m.sample_rate for m in group}
        if len(rates) != 1:
            raise ValueError(f"channels of recording {ts} have different sampling rates {rates}")
        samples = np.array([m.samples[:n] for m in group], dtype=np.int32)
        meta = {
            "source": source,
            "complete": all(m.complete for m in group) and all(len(m.samples) == n for m in group),
            "channels": [_meta(m) for m in group],
            **(extra or {}),
        }
        out.append(
            RawRecording(
                device="hilo_band",
                t0_unix=float(ts),
                fs=float(rates.pop()),
                samples=samples if len(group) > 1 else samples[0],
                channel_names=[f"ppg{i}" for i in range(len(group))],
                record_id=f"hilo_band:{source}:{ts}",
                meta=meta,
            )
        )
    return out


@register
class HiloBandReader(DeviceReader):
    """Read the Hilo band over BLE.

    Options for :meth:`read`:
      address  BLE address of the (already paired) band, required
      mode     "stored"   : fetch recordings stored on the band (default)
               "triggered": start new measurement(s) and fetch them
      part     trigger characteristic 1 or 2 (mode "triggered", default 1)
      count    number of triggered measurements (default 1)
      pause    seconds between triggered measurements (default 10)
      log      callable for progress messages (default: silent)
      delete_after_read
               opt-in, default False (mode "stored" only): after a complete transfer, delete
               the recordings from the band - only for people who do NOT use the Hilo app
      commit   required with delete_after_read: ``commit(recordings) -> bool`` must store
               them and return True only once verified; nothing is deleted otherwise
      context_sink
               optional (mode "stored" only): also fetch the band's raw context data in the
               same connection, read-only, and pass the ``ContextResult`` to this callable
      status_sink
               optional ``status_sink(device, info)``, called once per connection with the
               battery level (``battery_pct``) and firmware
    """

    name = "hilo_band"
    description = "Hilo band: 30 s raw PPG recordings over BLE (read-only)"
    kind = "ppg"

    @classmethod
    def matches_advertisement(cls, name: str, service_uuids: list[str]) -> bool:
        from ppgwb.devices.hilo_band.protocol import is_band_advertisement

        return is_band_advertisement(name, service_uuids)

    async def pair(self, address: str, account: str, **options: Any) -> dict[str, Any]:
        """One-time pairing of your own band with this computer (interoperability).

        ``account`` is your Hilo account e-mail, used only locally to compute the band's
        expected user hash (not stored, not transmitted elsewhere). See the pairing module.
        """
        return await pairing.pair(address, account, log=options.get("log") or (lambda _: None))

    async def read(self, **options: Any) -> list[RawRecording]:
        address = options.get("address")
        if not address:
            raise ValueError("hilo_band: option 'address' (BLE address of the band) is required")
        mode = options.get("mode", "stored")
        log = options.get("log") or (lambda _: None)
        gate = None
        context_sink = options.get("context_sink")
        status_sink = options.get("status_sink")
        if context_sink is not None and mode != "stored":
            raise ValueError("hilo_band: context data is fetched only in mode 'stored'")
        if options.get("delete_after_read"):
            commit = options.get("commit")
            if mode != "stored":
                raise ValueError("hilo_band: delete_after_read only applies to mode 'stored'")
            if commit is None:
                raise ValueError(
                    "hilo_band: delete_after_read needs a 'commit' callback that "
                    "stores the recordings and returns True once verified"
                )

            async def gate(res: ble.TransferResult) -> bool:
                raws = measurements_to_raw(
                    res.measurements, "stored", {"firmware": res.info.get("firmware")}
                )
                return bool(commit(raws))

        async with await ble.connect(address) as client:
            if mode == "stored":
                res = await ble.fetch_stored(client, log, before_delete=gate)
                if status_sink is not None:
                    status_sink(self.name, res.info)
                if context_sink is not None:
                    context_sink(await ble.fetch_context(client, log))
                log(
                    f"packets {res.packets}, end marker {'yes' if res.end_marker else 'NO'}, "
                    f"recordings {len(res.measurements)}"
                )
                info = {"firmware": res.info.get("firmware")}
                return measurements_to_raw(res.measurements, "stored", info)
            if mode == "triggered":
                info = await ble.device_info(client)
                log(f"battery {info['battery_pct']} %")
                if status_sink is not None:
                    status_sink(self.name, info)
                part = int(options.get("part", 1))
                count = int(options.get("count", 1))
                pause = float(options.get("pause", 10))
                out: list[RawRecording] = []
                for k in range(count):
                    if k:
                        log(f"pause {pause:.0f} s")
                        await asyncio.sleep(pause)
                    log(f"measurement {k + 1}/{count} (part {part}) - keep the arm still")
                    res = await ble.trigger_measurement(client, part, log)
                    log(
                        f"packets {res.packets}, end marker {'yes' if res.end_marker else 'NO'}, "
                        f"recordings {len(res.measurements)}, "
                        f"disturbances {res.info['n_disturbances']}"
                    )
                    out += measurements_to_raw(
                        res.measurements,
                        "triggered",
                        {"firmware": info.get("firmware"), **res.info},
                    )
                return out
            raise ValueError(f"hilo_band: unknown mode {mode!r} (use 'stored' or 'triggered')")
