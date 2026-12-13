import asyncio
import struct

import numpy as np
import pytest

from ppgwb.devices.hilo_band import ble
from ppgwb.devices.hilo_band.protocol import (
    ACK_DELETE,
    BATTERY,
    CTX_OP_COUNT,
    CTX_OP_FETCH,
    END_MARKER,
    FIRMWARE,
    NO_OF_FRAMES,
    RAW_DATA,
    RAW_DATA_CONTROL_POINT,
    TRIGGER,
    PacketAssembler,
    parse_ctx_count,
)
from ppgwb.devices.hilo_band.reader import measurement_to_raw, measurements_to_raw
from ppgwb.io import RawStore
from ppgwb.standardize import to_record


def _measurement_body(ts, samples):
    body = struct.pack(">IHH", ts, 11, 100) + bytes([2, 12])
    return body + b"".join(int(s).to_bytes(3, "big", signed=True) for s in samples) + bytes(13)


def build_packets(ts, samples, chunk=200, drop=None, extra_measurements=()):
    """Packets for one transfer; extra_measurements = [(ts, samples), ...] follow the first."""
    pkts, seq = [], 0
    bodies = [(ts, samples), *extra_measurements]
    for k, (t, smp) in enumerate(bodies):
        body = _measurement_body(t, smp)
        if k == len(bodies) - 1:
            body += END_MARKER
        for i, off in enumerate(range(0, len(body), chunk)):
            part = body[off : off + chunk]
            pkts.append(struct.pack(">HB", seq | (0x8000 if i == 0 else 0), len(part)) + part)
            seq += 1
    if drop is not None:
        del pkts[drop]
    return pkts


def test_assemble_and_adapt():
    samples = -np.arange(3000) + 1000
    asm = PacketAssembler()
    for p in build_packets(1_800_000_000, samples):
        asm.feed(p)
    (m,) = asm.measurements()
    assert asm.finished and m.complete
    assert m.sample_rate == 100 and m.samples[:3] == [1000, 999, 998]
    rec = to_record(measurement_to_raw(m))
    assert rec.fs == 100 and rec.n_samples == 3000
    assert rec.signal[0, 0] == -1000  # inverted: pulse peaks up
    assert rec.t0.timestamp() == 1_800_000_000


def test_gap_marks_incomplete():
    asm = PacketAssembler()
    for p in build_packets(1_800_000_000, np.zeros(3000), drop=5):
        asm.feed(p)
    (m,) = asm.measurements()
    assert not m.complete


class FakeBand:
    """Minimal stand-in for a connected BleakClient talking to a band."""

    def __init__(self, stored=(), trigger_result=(), trigger_status=(b"\x00", b"\x01", b"\x02")):
        self.stored = list(stored)
        self.trigger_result = list(trigger_result)
        self.trigger_status = list(trigger_status)
        self.subscribed: dict[str, object] = {}
        self.calls: list[tuple[str, str]] = []

    async def read_gatt_char(self, char):
        return {
            BATTERY: bytes([77]),
            FIRMWARE: b"G1-3.0",
            NO_OF_FRAMES: (len(self.stored)).to_bytes(2, "big"),
        }[char]

    async def write_gatt_char(self, *_a, **_k):  # the reader must never write
        raise AssertionError("write_gatt_char called")

    async def start_notify(self, char, cb):
        self.calls.append(("start", char))
        self.subscribed[char] = cb
        if char == RAW_DATA:
            pkts = (
                self.stored
                if not any(c in self.subscribed for c in TRIGGER.values())
                else self.trigger_result
            )
            asyncio.get_running_loop().call_soon(self._send, char, pkts)
        elif char in TRIGGER.values():
            asyncio.get_running_loop().call_soon(self._send, char, self.trigger_status)

    def _send(self, char, pkts):
        for p in pkts:
            self.subscribed[char](char, bytearray(p))

    async def stop_notify(self, char):
        self.calls.append(("stop", char))
        self.subscribed.pop(char, None)


def test_fetch_stored_reads_without_writing():
    band = FakeBand(
        stored=build_packets(
            1_800_000_000, np.arange(3000), extra_measurements=[(1_800_000_600, np.zeros(3000))]
        )
    )
    res = asyncio.run(ble.fetch_stored(band))
    assert res.end_marker and [m.timestamp for m in res.measurements] == [
        1_800_000_000,
        1_800_000_600,
    ]
    assert res.info["battery_pct"] == 77 and res.info["firmware"] == "G1-3.0"
    assert band.subscribed == {}  # everything unsubscribed again


def test_trigger_subscribes_raw_only_after_done():
    pkts = build_packets(
        1_800_000_000, np.arange(3000), extra_measurements=[(1_800_000_000, -np.arange(3000))]
    )
    band = FakeBand(
        trigger_result=pkts, trigger_status=[b"\x00", b"\x01", b"\x05", b"\x01", b"\x02"]
    )
    res = asyncio.run(ble.trigger_measurement(band, part=2))
    assert band.calls == [
        ("start", TRIGGER[2]),
        ("start", RAW_DATA),
        ("stop", RAW_DATA),
        ("stop", TRIGGER[2]),
    ]
    assert res.info["n_disturbances"] == 1 and res.end_marker
    (raw,) = measurements_to_raw(res.measurements, "triggered", res.info)
    assert raw.samples.shape == (2, 3000) and raw.channel_names == ["ppg0", "ppg1"]
    rec = to_record(raw)
    assert rec.n_channels == 2 and rec.signal[0, 1] == -1 and rec.signal[1, 1] == 1


def test_trigger_rejects_unknown_part():
    with pytest.raises(ValueError):
        asyncio.run(ble.trigger_measurement(FakeBand(), part=3))


def test_store_roundtrip_and_upgrade(tmp_path):
    asm = PacketAssembler()
    for p in build_packets(1_800_000_000, np.arange(3000), drop=5):
        asm.feed(p)
    (incomplete,) = measurements_to_raw(asm.measurements(), "stored")
    asm = PacketAssembler()
    for p in build_packets(1_800_000_000, np.arange(3000)):
        asm.feed(p)
    (complete,) = measurements_to_raw(asm.measurements(), "stored")
    with RawStore(tmp_path / "s.sqlite") as store:
        assert store.add([incomplete]) == 1
        assert store.add([incomplete]) == 0  # idempotent
        assert store.add([complete]) == 1  # complete replaces incomplete
        back = store.get(complete.record_id)
        np.testing.assert_array_equal(back.samples, complete.samples)
        assert back.meta["complete"] and store.count() == 1


def test_pairing_helpers_are_deterministic_and_local():
    from ppgwb.devices.hilo_band import pairing

    h = pairing.username_hash("user@example.org")
    assert h == pairing.username_hash("user@example.org") and len(h) == 64
    assert h != pairing.username_hash("other@example.org")
    pin = pairing.derive_pin(b"Maker", b"SN123", bytes(range(16)))
    assert pin[0] == 0x4C and len(pin) == 7
    assert pin == pairing.derive_pin(b"Maker", b"SN123", bytes(range(16)))


# --- opt-in delete after read ------------------------------------------------------------------


class DeletingBand(FakeBand):
    """FakeBand that accepts the delete acknowledge and logs the order of events."""

    def __init__(self, stored=(), grow_during_transfer=0):
        super().__init__(stored=stored)
        self.events: list[str] = []
        self.writes: list[tuple[str, bytes]] = []
        self.grow = grow_during_transfer
        self.transferred = False

    async def read_gatt_char(self, char):
        if char == NO_OF_FRAMES:  # a real band reports one less than it sends
            n = max(len(self.stored) - 1, 0) + (self.grow if self.transferred else 0)
            return n.to_bytes(2, "big")
        return await super().read_gatt_char(char)

    def _send(self, char, pkts):
        super()._send(char, pkts)
        self.transferred = True

    async def write_gatt_char(self, char, data, response=False):
        self.events.append("write")
        self.writes.append((char, bytes(data)))
        if char == RAW_DATA and bytes(data) == ACK_DELETE:
            self.stored = []


def _gate(band, ok=True):
    async def gate(res):
        band.events.append("commit")
        return ok

    return gate


def _two_recordings():
    return build_packets(
        1_800_000_000, np.arange(3000), extra_measurements=[(1_800_000_600, np.zeros(3000))]
    )


def test_delete_only_after_commit_and_complete_transfer():
    band = DeletingBand(stored=_two_recordings())
    res = asyncio.run(ble.fetch_stored(band, before_delete=_gate(band)))
    assert band.events == ["commit", "write"]  # stored first, then delete
    assert band.writes == [(RAW_DATA, ACK_DELETE)]
    assert res.info["deleted"] and res.info["frames_after_delete"] == 0
    assert band.subscribed == {}


def test_no_delete_if_commit_not_confirmed():
    band = DeletingBand(stored=_two_recordings())
    res = asyncio.run(ble.fetch_stored(band, before_delete=_gate(band, ok=False)))
    assert band.writes == [] and not res.info["deleted"]
    assert "confirmed" in res.info["delete_skipped"]


def test_no_delete_on_incomplete_transfer():
    band = DeletingBand(stored=build_packets(1_800_000_000, np.zeros(3000), drop=5))
    res = asyncio.run(ble.fetch_stored(band, before_delete=_gate(band)))
    assert band.writes == [] and "commit" not in band.events  # not even asked to commit
    assert not res.info["deleted"]


def test_no_delete_if_new_data_arrived_during_transfer():
    band = DeletingBand(stored=_two_recordings(), grow_during_transfer=7)
    res = asyncio.run(ble.fetch_stored(band, before_delete=_gate(band)))
    assert band.writes == [] and "new data arrived" in res.info["delete_skipped"]


def test_deletion_check_requires_announced_packet_count():
    asm = PacketAssembler()
    pkts = _two_recordings()
    for p in pkts:
        asm.feed(p)
    res = ble.TransferResult(asm.measurements(), asm.packets, asm.finished, {})
    n = len(pkts) - 1  # what a real band reports
    assert ble.deletion_check(res, n, n) is None
    assert ble.deletion_check(res, n, 0) is None  # "pending" counter semantics
    assert "announced" in ble.deletion_check(res, len(pkts), len(pkts))
    assert "announced" in ble.deletion_check(res, n + 3, n + 3)


def test_reader_refuses_delete_without_commit_or_in_triggered_mode():
    from ppgwb.devices.hilo_band.reader import HiloBandReader

    r = HiloBandReader()
    with pytest.raises(ValueError, match="commit"):
        asyncio.run(r.read(address="AA:BB:CC:DD:EE:FF", delete_after_read=True))
    with pytest.raises(ValueError, match="stored"):
        asyncio.run(
            r.read(
                address="AA:BB:CC:DD:EE:FF",
                mode="triggered",
                delete_after_read=True,
                commit=lambda _: True,
            )
        )


def test_store_and_verify_roundtrip(tmp_path):
    from ppgwb.cli import _store_and_verify

    asm = PacketAssembler()
    for p in _two_recordings():
        asm.feed(p)
    recs = measurements_to_raw(asm.measurements(), "stored", {})
    stored = {"new": 0}
    with RawStore(tmp_path / "s.sqlite") as store:
        assert _store_and_verify(store, recs, stored) and stored["new"] == 2
        assert not _store_and_verify(store, [], stored)  # nothing to confirm


# --- context data (read-only) -------------------------------------------------------------------


class ContextBand(FakeBand):
    """FakeBand answering the context opcodes on the raw-data control point."""

    def __init__(self, ctx_packets=(), stored=()):
        super().__init__(stored=stored)
        self.ctx_packets = list(ctx_packets)
        self.writes: list[tuple[str, bytes]] = []

    async def write_gatt_char(self, char, data, response=False):
        data = bytes(data)
        self.writes.append((char, data))
        assert char == RAW_DATA_CONTROL_POINT and data in (CTX_OP_COUNT, CTX_OP_FETCH), (
            f"unexpected write {char} {data.hex()}"
        )
        cb = self.subscribed[char]
        loop = asyncio.get_running_loop()
        if data == CTX_OP_COUNT:
            answer = bytes([0]) + len(self.ctx_packets).to_bytes(3, "little")
            loop.call_soon(cb, char, bytearray(answer))
        else:
            for p in self.ctx_packets:
                loop.call_soon(cb, char, bytearray(p))


def test_parse_ctx_count_is_little_endian():
    assert parse_ctx_count(bytes.fromhex("00030000")) == 3
    assert parse_ctx_count(bytes.fromhex("02aabb")) is None
    assert parse_ctx_count(b"\x00") is None


def test_fetch_context_sends_only_count_and_fetch():
    pkts = [bytes([2]) + bytes([i]) * 20 for i in range(3)]
    band = ContextBand(ctx_packets=pkts)
    res = asyncio.run(ble.fetch_context(band))
    assert res.packets == pkts and res.announced == 3 and res.complete
    assert [d for _, d in band.writes] == [CTX_OP_COUNT, CTX_OP_FETCH]
    assert band.subscribed == {}


def test_fetch_context_empty_band_does_not_fetch():
    band = ContextBand()
    res = asyncio.run(ble.fetch_context(band))
    assert res.packets == [] and res.announced == 0
    assert [d for _, d in band.writes] == [CTX_OP_COUNT]


def test_store_context_dedup_keeps_genuine_repeats(tmp_path):
    a, b = b"\x02first", b"\x02second"
    with RawStore(tmp_path / "s.sqlite") as store:
        assert store.add_context("hilo_band", [a, b, a]) == 3  # the repeat of a is kept
        assert store.add_context("hilo_band", [a, b, a, b"\x02new"]) == 1
        assert [p["payload"] for p in store.context_packets()] == [a, b, a, b"\x02new"]


def test_reader_reports_status_once_per_connection(monkeypatch):
    from ppgwb.devices.hilo_band import reader as band_reader

    band = FakeBand(stored=build_packets(1_800_000_000, np.arange(3000)))

    class _Conn:
        async def __aenter__(self):
            return band

        async def __aexit__(self, *exc):
            return False

    async def fake_connect(_address):
        return _Conn()

    monkeypatch.setattr(band_reader.ble, "connect", fake_connect)
    seen = []
    recs = asyncio.run(
        band_reader.HiloBandReader().read(
            address="AA:BB:CC:DD:EE:FF", status_sink=lambda d, i: seen.append((d, i))
        )
    )
    assert len(recs) == 1
    assert [(d, i["battery_pct"], i["firmware"]) for d, i in seen] == [("hilo_band", 77, "G1-3.0")]
