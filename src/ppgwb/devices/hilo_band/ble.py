"""Bluetooth access to the Hilo band. Read-only by default.

By default it writes nothing that changes data on the band, so recordings stay there. The single
exception is the explicit opt-in ``before_delete`` of :func:`fetch_stored`: after a complete,
verified transfer whose data the caller has confirmed as stored, it sends the acknowledge that
makes the band delete the transferred recordings.

Context data (:func:`fetch_context`) is requested with the opcodes "count" and "fetch" on the
raw-data control point, which leave the data on the band.

The client is anything with bleak's ``BleakClient`` interface (``read_gatt_char``,
``start_notify``, ``stop_notify``); tests pass a fake.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from ppgwb.devices.hilo_band.protocol import (
    ACK_DELETE,
    BATTERY,
    CTX_ANSWER_DATA,
    CTX_OP_COUNT,
    CTX_OP_FETCH,
    FIRMWARE,
    NO_OF_FRAMES,
    RAW_DATA,
    RAW_DATA_CONTROL_POINT,
    TRIGGER,
    TRIGGER_DISTURBANCE,
    TRIGGER_DONE,
    TRIGGER_STATUS,
    Measurement,
    PacketAssembler,
)

STORED_IDLE_TIMEOUT_S = 8.0  # no packet for this long -> transfer considered finished
STORED_TOTAL_TIMEOUT_S = 180.0  # upper bound for one complete transfer
TRIGGER_IDLE_TIMEOUT_S = 3.0  # no packet for this long after "done" -> transfer finished
TRIGGER_TIMEOUT_S = 150.0  # max. time until the band reports "done"
CTX_ANSWER_TIMEOUT_S = 10.0  # max. wait for the answer to the count request
CTX_IDLE_TIMEOUT_S = 8.0  # no context packet for this long -> transfer finished
CTX_TOTAL_TIMEOUT_S = 300.0  # upper bound for one context transfer
SCAN_TIMEOUT_S = 20.0

Log = Callable[[str], None]


def _quiet(_: str) -> None:
    pass


@dataclass
class TransferResult:
    measurements: list[Measurement]
    packets: int
    end_marker: bool
    info: dict[str, Any] = field(default_factory=dict)


async def connect(address: str, timeout: float = SCAN_TIMEOUT_S):
    """Return an (unconnected) BleakClient for the band; use it with ``async with``."""
    from bleak import BleakClient, BleakScanner

    dev = await BleakScanner.find_device_by_address(address, timeout=timeout)
    if dev is None:
        raise RuntimeError(
            f"band {address} not found - out of range, or connected to the phone? "
            "(switch off Bluetooth on the phone while reading)"
        )
    return BleakClient(dev, timeout=timeout)


async def device_info(client) -> dict[str, Any]:
    info: dict[str, Any] = {"battery_pct": (await client.read_gatt_char(BATTERY))[0]}
    try:
        info["firmware"] = bytes(await client.read_gatt_char(FIRMWARE)).decode(errors="replace")
    except Exception:  # firmware characteristic is optional for reading data
        info["firmware"] = None
    return info


async def _collect(
    asm: PacketAssembler, got: asyncio.Event, idle_s: float, total_s: float | None = None
) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + total_s if total_s else None
    while not asm.finished and (deadline is None or loop.time() < deadline):
        got.clear()
        try:
            await asyncio.wait_for(got.wait(), idle_s)
        except TimeoutError:
            break


DeleteGate = Callable[["TransferResult"], Awaitable[bool]]


def deletion_check(res: TransferResult, frames_before: int, frames_now: int) -> str | None:
    """Why deleting would be unsafe, or ``None`` if it is safe. Pure and fail-safe.

    Deleting is allowed only for a transfer that is provably complete: an end marker, no
    missing packets in any recording, exactly the announced number of packets (the band
    reports one less than it sends - observed consistently, presumably the end-marker packet
    is not counted), and no new data having arrived meanwhile. ``frames_now`` is accepted if
    it is 0 (counter of packets still pending) or unchanged (counter of packets stored);
    anything else means the band's content changed during the transfer, and deleting could
    lose an unread recording.
    """
    if not res.measurements:
        return "nothing was transferred"
    if not res.end_marker:
        return "transfer incomplete (no end marker)"
    if any(not m.complete for m in res.measurements):
        return "a recording has missing packets"
    if res.packets != frames_before + 1:
        return (
            f"received {res.packets} packets, but the band announced {frames_before} "
            f"(expected {frames_before + 1} including the end marker)"
        )
    if frames_now not in (0, frames_before):
        return (
            f"band now reports {frames_now} frames (was {frames_before}): new data arrived "
            "during the transfer"
        )
    return None


async def fetch_stored(
    client, log: Log = _quiet, before_delete: DeleteGate | None = None
) -> TransferResult:
    """Fetch all recordings currently stored on the band.

    Read-only unless ``before_delete`` is given. Then, still within this connection and only
    if :func:`deletion_check` passes, ``before_delete(result)`` is awaited - it must persist the
    data and return ``True`` only once it is verifiably stored. Only then is the delete
    acknowledge sent. Any failure leaves the data on the band.
    """
    info = await device_info(client)
    frames = int.from_bytes(await client.read_gatt_char(NO_OF_FRAMES), "big")
    info["frames_reported"] = frames
    log(f"battery {info['battery_pct']} %, frames reported {frames}")
    asm = PacketAssembler()
    if frames == 0:
        return TransferResult([], 0, False, info)
    got = asyncio.Event()

    def on_packet(_char, data: bytearray) -> None:
        asm.feed(bytes(data))
        got.set()

    await client.start_notify(RAW_DATA, on_packet)
    try:
        await _collect(asm, got, STORED_IDLE_TIMEOUT_S, STORED_TOTAL_TIMEOUT_S)
        res = TransferResult(asm.measurements(), asm.packets, asm.finished, info)
        if before_delete is not None:
            await _delete_if_safe(client, res, frames, before_delete, log)
    finally:
        await client.stop_notify(RAW_DATA)
    return res


async def _delete_if_safe(
    client, res: TransferResult, frames_before: int, before_delete: DeleteGate, log: Log
) -> None:
    res.info["deleted"] = False
    frames_now = int.from_bytes(await client.read_gatt_char(NO_OF_FRAMES), "big")
    res.info["frames_before_delete"] = frames_now
    reason = deletion_check(res, frames_before, frames_now)
    if reason is None and not await before_delete(res):
        reason = "the data could not be confirmed as stored"
    if reason is not None:
        res.info["delete_skipped"] = reason
        log(f"NOT deleting from the band: {reason}")
        return
    await client.write_gatt_char(RAW_DATA, ACK_DELETE, response=True)
    after = int.from_bytes(await client.read_gatt_char(NO_OF_FRAMES), "big")
    res.info["deleted"] = True
    res.info["frames_after_delete"] = after
    log(f"deleted {len(res.measurements)} recordings from the band; it now reports {after} frames")


async def trigger_measurement(client, part: int = 1, log: Log = _quiet) -> TransferResult:
    """Start one 30 s measurement on the band and fetch the resulting recording(s).

    ``part`` selects the trigger characteristic (1 or 2, see protocol.TRIGGER).
    Keep the arm still; disturbances make the band restart the measurement.
    """
    if part not in TRIGGER:
        raise ValueError(f"part must be one of {sorted(TRIGGER)}")
    char = TRIGGER[part]
    t0 = time.monotonic()
    events: list[tuple[float, str]] = []
    done, got = asyncio.Event(), asyncio.Event()
    asm = PacketAssembler()

    def on_status(_char, data: bytearray) -> None:
        b = bytes(data)
        events.append((round(time.monotonic() - t0, 2), b.hex()))
        label = TRIGGER_STATUS.get(b[0], "?") if b else ""
        log(f"{events[-1][0]:7.2f} s  status {b.hex()} {label}")
        if b == TRIGGER_DONE:
            done.set()

    def on_raw(_char, data: bytearray) -> None:
        asm.feed(bytes(data))
        got.set()

    await client.start_notify(char, on_status)
    try:
        try:
            await asyncio.wait_for(done.wait(), TRIGGER_TIMEOUT_S)
        except TimeoutError:
            raise RuntimeError(
                f"band did not report 'done' within {TRIGGER_TIMEOUT_S:.0f} s"
            ) from None
        # RAW_DATA must be enabled only now (after "done"), with the trigger still enabled.
        await client.start_notify(RAW_DATA, on_raw)
        try:
            await _collect(asm, got, TRIGGER_IDLE_TIMEOUT_S)
        finally:
            await client.stop_notify(RAW_DATA)
    finally:
        await client.stop_notify(char)
    info = {
        "part": part,
        "status_events": events,
        "n_disturbances": sum(1 for _, h in events if bytes.fromhex(h) in TRIGGER_DISTURBANCE),
    }
    return TransferResult(asm.measurements(), asm.packets, asm.finished, info)


@dataclass
class ContextResult:
    packets: list[bytes]  # raw 0x02 packets, in arrival order, undecoded
    announced: int | None
    other: list[bytes] = field(default_factory=list)  # unexpected answers, kept for analysis

    @property
    def complete(self) -> bool:
        """True if exactly the announced number of packets arrived."""
        return self.announced is not None and len(self.packets) == self.announced


async def fetch_context(client, log: Log = _quiet) -> ContextResult:
    """Fetch the band's context data, read-only: sends only "count" (0x00) and "fetch" (0x01).

    The data stays on the band, so every read delivers it again until something else removes
    it. Packets are returned raw; the format is unknown.
    """
    from ppgwb.devices.hilo_band.protocol import parse_ctx_count

    answers: asyncio.Queue[bytes] = asyncio.Queue()
    await client.start_notify(
        RAW_DATA_CONTROL_POINT, lambda _c, data: answers.put_nowait(bytes(data))
    )
    res = ContextResult([], None)
    try:
        await client.write_gatt_char(RAW_DATA_CONTROL_POINT, CTX_OP_COUNT, response=True)
        try:
            while res.announced is None:
                a = await asyncio.wait_for(answers.get(), CTX_ANSWER_TIMEOUT_S)
                res.announced = parse_ctx_count(a)
                if res.announced is None:
                    res.other.append(a)
        except TimeoutError:
            log("context: no answer to the count request")
            return res
        log(f"context packets announced: {res.announced}")
        if res.announced == 0:
            return res
        await client.write_gatt_char(RAW_DATA_CONTROL_POINT, CTX_OP_FETCH, response=True)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + CTX_TOTAL_TIMEOUT_S
        while loop.time() < deadline and not res.complete:
            try:
                a = await asyncio.wait_for(answers.get(), CTX_IDLE_TIMEOUT_S)
            except TimeoutError:
                break
            (res.packets if a[:1] == bytes([CTX_ANSWER_DATA]) else res.other).append(a)
        log(
            f"context packets received: {len(res.packets)}"
            f"{'' if res.complete else ' (count does not match the announcement)'}"
        )
    finally:
        await client.stop_notify(RAW_DATA_CONTROL_POINT)
    return res
