"""Find supported devices nearby by their Bluetooth advertisement, to learn their addresses.

Every registered reader can recognize its own advertisement
(:meth:`~ppgwb.devices.base.DeviceReader.matches_advertisement`), so new devices become
discoverable by implementing that one hook. Scanning is passive: nothing is connected to.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Found:
    device: str  # registry name, e.g. "hilo_band"
    address: str  # BLE address to put into the config
    name: str  # advertised local name - may embed a device identifier, keep it private
    rssi: int | None  # signal strength (closer to 0 = nearer)


def classify(name: str, service_uuids: list[str], readers: dict | None = None) -> list[str]:
    """Registry names of the readers that recognize this advertisement (pure, no Bluetooth)."""
    if readers is None:
        from ppgwb.devices.registry import available

        readers = available()
    return [
        dev
        for dev, cls in readers.items()
        if cls.matches_advertisement(name or "", list(service_uuids or []))
    ]


async def scan(timeout: float = 15.0, device: str | None = None) -> list[Found]:
    """Scan for ``timeout`` seconds; return the supported devices seen (optionally one kind)."""
    from bleak import BleakScanner

    from ppgwb.devices.registry import available

    readers = {k: v for k, v in available().items() if device is None or k == device}
    seen = await BleakScanner.discover(timeout=timeout, return_adv=True)
    out = [
        Found(dev, address, adv.local_name or d.name or "", adv.rssi)
        for address, (d, adv) in seen.items()
        for dev in classify(adv.local_name or d.name or "", adv.service_uuids, readers)
    ]
    return sorted(out, key=lambda f: (f.device, -(f.rssi if f.rssi is not None else -999)))
