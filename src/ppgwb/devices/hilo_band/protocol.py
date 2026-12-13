"""Hilo band (firmware G1-3.x): packet and measurement format of the raw PPG data.

Raw data arrives as notifications on RAW_DATA (a6b41002):
    [seq u16 BE, bit 15 = start of a measurement][len u8][payload: len bytes]
The concatenated payloads of one measurement (9023 bytes):
    0..3    Unix time (u32 BE, start of the measurement)
    4..5    unknown (u16 BE, usually 11)
    6..7    sampling rate in Hz (u16 BE, 100)
    8       unknown (so far always 2)
    9       unknown (10..18)
    10..    3000 PPG samples, 24-bit signed BE each (= 30 s at 100 Hz)
    rest    13-byte trailer, meaning unknown (kept raw)
The transfer ends with the marker 93 ce 58 0d de.

Triggered measurements: enabling notifications on TRIGGER[1] or TRIGGER[2] starts a 30 s
measurement. Status notifications: 00 accepted, 01 measuring, 04/05 disturbance (followed by
a new 01), 02 done. Right after 02, notifications on RAW_DATA must be enabled freshly; the
band then sends the new recording(s) (part 2: two channels with the same timestamp).

This module is pure parsing: no Bluetooth, no I/O.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

RAW_DATA = "a6b41002-003d-4e65-9208-08f4db958863"
NO_OF_FRAMES = "a6b41003-003d-4e65-9208-08f4db958863"
RAW_DATA_SERVICE = "a6b41001-003d-4e65-9208-08f4db958863"  # advertised by the band
# Acknowledge written to RAW_DATA after a complete transfer; the band then deletes the
# transferred recordings. Only ever sent on explicit opt-in (``delete_after_read``) and only
# after the data is verifiably stored.
ACK_DELETE = bytes.fromhex("cafe")

# Context data: a second kind of data stored on the band, presumably motion / activity. Its
# format is unknown. Requested via opcodes on the raw-data control point; answers arrive as
# notifications on the same characteristic, first byte = answer type.
RAW_DATA_CONTROL_POINT = "a6b41005-003d-4e65-9208-08f4db958863"
CTX_OP_COUNT = b"\x00"  # answer: 0x00 + number of context packets
CTX_OP_FETCH = b"\x01"  # answer: stream of packets starting with 0x02
# Other opcodes may change data on the band; this project sends none of them.
CTX_ANSWER_COUNT = 0x00
CTX_ANSWER_DATA = 0x02
CTX_ANSWER_DELETED = 0x07


def parse_ctx_count(payload: bytes) -> int | None:
    """Context packet count from a 0x00 answer (little-endian), or ``None`` if it is not one."""
    if len(payload) < 2 or payload[0] != CTX_ANSWER_COUNT:
        return None
    return int.from_bytes(payload[1:], "little")


NAME_PREFIX = "AKTIIA P"  # advertised local name prefix


def is_band_advertisement(name: str, service_uuids: list[str]) -> bool:
    """Recognize the band by its advertised raw-data service, or else by its name prefix.

    The service UUID is the robust signal (it survives a rename); the name is a fallback for
    scanners that do not report service UUIDs. Note the full name embeds a device identifier:
    do not publish it.
    """
    if RAW_DATA_SERVICE in {u.lower() for u in service_uuids or []}:
        return True
    return (name or "").upper().startswith(NAME_PREFIX)


BATTERY = "00002a19-0000-1000-8000-00805f9b34fb"
FIRMWARE = "00002a26-0000-1000-8000-00805f9b34fb"
SERIAL = "00002a25-0000-1000-8000-00805f9b34fb"
MANUFACTURER = "00002a29-0000-1000-8000-00805f9b34fb"
TOKEN_AUTHORIZATION = "3a350002-e7cc-4d7f-9683-ed4cb1001cd1"
TRIGGER = {
    1: "dd890004-bce5-4d8a-8af8-9b2125d125a5",
    2: "dd890005-bce5-4d8a-8af8-9b2125d125a5",
}
TRIGGER_STATUS = {
    0x00: "accepted",
    0x01: "measuring",
    0x02: "done",
    0x04: "disturbance",
    0x05: "disturbance",
}
TRIGGER_DONE = b"\x02"
TRIGGER_DISTURBANCE = (b"\x04", b"\x05")

END_MARKER = bytes.fromhex("93ce580dde")
HEADER_LEN = 10
SAMPLE_BYTES = 3
DEFAULT_N_SAMPLES = 3000


@dataclass
class Measurement:
    timestamp: int
    field_4: int
    sample_rate: int
    field_8: int
    field_9: int
    samples: list[int]
    trailer: bytes
    complete: bool  # False if packets were missing (gap in the sequence number)

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sample_rate if self.sample_rate else 0.0


@dataclass
class _RawRecord:
    data: bytearray = field(default_factory=bytearray)
    complete: bool = True


def parse_measurement(
    raw: bytes, complete: bool = True, n_samples: int = DEFAULT_N_SAMPLES
) -> Measurement:
    ts, f4, rate = struct.unpack(">IHH", raw[:8])
    end = HEADER_LEN + n_samples * SAMPLE_BYTES
    if len(raw) < end:  # incomplete: keep whole samples only
        end = HEADER_LEN + (len(raw) - HEADER_LEN) // SAMPLE_BYTES * SAMPLE_BYTES
        complete = False
    samples = [
        int.from_bytes(raw[i : i + 3], "big", signed=True)
        for i in range(HEADER_LEN, end, SAMPLE_BYTES)
    ]
    return Measurement(ts, f4, rate, raw[8], raw[9], samples, bytes(raw[end:]), complete)


class PacketAssembler:
    """Assembles RAW_DATA notifications into measurements."""

    def __init__(self) -> None:
        self.records: list[_RawRecord] = []
        self.last_seq: int | None = None
        self.packets = 0
        self.finished = False

    def feed(self, pkt: bytes) -> None:
        if len(pkt) < 3:
            return
        seq_raw = struct.unpack(">H", pkt[:2])[0]
        start, seq = bool(seq_raw & 0x8000), seq_raw & 0x7FFF
        payload = bytes(pkt[3 : 3 + pkt[2]])
        self.packets += 1
        gap = self.last_seq is not None and seq != (self.last_seq + 1) & 0x7FFF
        self.last_seq = seq
        if payload.endswith(END_MARKER):
            payload = payload[: -len(END_MARKER)]
            self.finished = True
        if start or not self.records:
            self.records.append(_RawRecord())
        rec = self.records[-1]
        if gap:
            rec.complete = False
        rec.data.extend(payload)

    def measurements(self) -> list[Measurement]:
        return [
            parse_measurement(bytes(r.data), r.complete)
            for r in self.records
            if len(r.data) >= HEADER_LEN
        ]
