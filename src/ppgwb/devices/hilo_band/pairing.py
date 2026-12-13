"""One-time pairing (BLE bond) of a Hilo band with this computer, without the phone.

Interoperability only: this authorizes **your own** band with **your own** Hilo account so you
can read your own data. It performs the authorization handshake the band requires, then a
standard Just-Works BLE pairing. It does not bypass
anyone else's access and gives no access to other people's devices or data.

Handshake (firmware G1-3.x), followed by BLE pairing:
  1. write TOKEN_AUTHORIZATION: 0x4B + SHA-256(account e-mail)
  2. read  TOKEN_AUTHORIZATION: 16-byte token (only returned for the matching account)
  3. write TOKEN_AUTHORIZATION: 0x4C + 6 bytes derived from SHA-256(manufacturer + serial + token)
  4. BLE pairing (LE Secure Connections, Just Works)

The account e-mail is used only locally, to compute the hash written to your own band. It is
not stored and not sent anywhere else. Nothing else is written; no data is deleted.

Linux / BlueZ only. Requires bluetoothd (a running Bluetooth daemon). The Just-Works
confirmation is auto-accepted by a temporary BlueZ agent (equivalent to tapping "Pair?" on a
phone); this needs the optional dependency ``dbus-fast`` (install the ``ble`` extra).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any

from ppgwb.devices.hilo_band.protocol import (
    BATTERY,
    FIRMWARE,
    MANUFACTURER,
    NO_OF_FRAMES,
    SERIAL,
    TOKEN_AUTHORIZATION,
)

AGENT_PATH = "/ppgwb/pairing_agent"
Log = Callable[[str], None]


def _quiet(_: str) -> None:
    pass


def username_hash(email: str) -> str:
    """SHA-256 of the account e-mail, hex. Used only as the band's expected user hash."""
    return hashlib.sha256(email.encode()).hexdigest()


def derive_pin(manufacturer: bytes, serial: bytes, token: bytes) -> bytes:
    """0x4C + 6 bytes picked from SHA-256(manufacturer + serial + token)."""
    h = hashlib.sha256(manufacturer + serial + token).hexdigest()
    return bytes.fromhex("4c" + "".join(h[i : i + 2] for i in (0, 10, 20, 30, 40, 50)))


async def _register_agent():
    """Register a temporary BlueZ agent that auto-accepts the Just-Works confirmation."""
    from dbus_fast import BusType
    from dbus_fast.aio import MessageBus
    from dbus_fast.service import ServiceInterface, method

    class AutoAcceptAgent(ServiceInterface):
        def __init__(self) -> None:
            super().__init__("org.bluez.Agent1")

        @method()
        def Release(self):
            pass

        @method()
        def RequestConfirmation(self, device: "o", passkey: "u"):  # type: ignore[name-defined]  # noqa: F821,UP037
            pass

        @method()
        def RequestAuthorization(self, device: "o"):  # type: ignore[name-defined]  # noqa: F821,UP037
            pass

        @method()
        def AuthorizeService(self, device: "o", uuid: "s"):  # type: ignore[name-defined]  # noqa: F821,UP037
            pass

        @method()
        def Cancel(self):
            pass

    bus = await MessageBus(bus_type=BusType.SYSTEM).connect()
    bus.export(AGENT_PATH, AutoAcceptAgent())
    intro = await bus.introspect("org.bluez", "/org/bluez")
    mgr = bus.get_proxy_object("org.bluez", "/org/bluez", intro).get_interface(
        "org.bluez.AgentManager1"
    )
    await mgr.call_register_agent(AGENT_PATH, "NoInputNoOutput")
    await mgr.call_request_default_agent(AGENT_PATH)
    return bus


async def _unregister_agent(bus) -> None:
    try:
        intro = await bus.introspect("org.bluez", "/org/bluez")
        mgr = bus.get_proxy_object("org.bluez", "/org/bluez", intro).get_interface(
            "org.bluez.AgentManager1"
        )
        await mgr.call_unregister_agent(AGENT_PATH)
    finally:
        bus.disconnect()


async def _authorize(client, email: str, log: Log) -> None:
    await client.write_gatt_char(
        TOKEN_AUTHORIZATION, bytes.fromhex("4b" + username_hash(email)), response=True
    )
    token = bytes(await client.read_gatt_char(TOKEN_AUTHORIZATION))
    if not token or all(b == 0 for b in token):
        raise RuntimeError(
            "band returned no token - is this the account the band is registered to?"
        )
    manufacturer = bytes(await client.read_gatt_char(MANUFACTURER))
    serial = bytes(await client.read_gatt_char(SERIAL))
    log("token received, authorizing")
    await client.write_gatt_char(
        TOKEN_AUTHORIZATION, derive_pin(manufacturer, serial, token), response=True
    )


async def pair(
    address: str, email: str, log: Log = _quiet, timeout: float = 20.0
) -> dict[str, Any]:
    """Authorize and pair your own band. Returns basic device info on success."""
    from bleak import BleakClient, BleakScanner

    dev = await BleakScanner.find_device_by_address(address, timeout=timeout)
    if dev is None:
        raise RuntimeError(
            f"band {address} not found - not advertising, or connected to the phone?"
        )
    agent_bus = await _register_agent()
    try:
        async with BleakClient(dev, timeout=timeout) as client:
            log("connected")
            await _authorize(client, email, log)
            await client.pair()
            log("paired")
            fw = bytes(await client.read_gatt_char(FIRMWARE)).decode(errors="replace")
            battery = (await client.read_gatt_char(BATTERY))[0]
            frames = int.from_bytes(await client.read_gatt_char(NO_OF_FRAMES), "big")
            return {"firmware": fw, "battery_pct": battery, "frames_pending": frames}
    finally:
        await _unregister_agent(agent_bus)
