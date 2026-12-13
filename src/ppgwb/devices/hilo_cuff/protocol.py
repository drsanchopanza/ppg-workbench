"""Hilo/Aktiia cuff: BLE characteristics and result format.

The cuff is an upper-arm oscillometric blood-pressure cuff. Here it is used only as a
**reference device**: its values are labels for comparing and training algorithms.

Characteristics (as observed on the device):
  advertised name "AKTIIA C..."  normal; "OTA_..." is firmware-update mode (ignored)
  a6b40002 notify  MEASUREMENT. Subscribing STARTS inflation. Result: 1 packet, 4 bytes
                   = dia, sys, mean pressure, pulse rate (1 byte each)
  a6b40003 read    STATUS after the measurement: 2 = OK; otherwise the error code is in the
                   first byte of the result packet (2 = motion, 1/3 = measurement error)
  2a19 / 2a24-2a29 battery, model, serial, firmware, hardware, manufacturer
  ff01             firmware-update command - NEVER written by this package
"""

from __future__ import annotations

NAME_PREFIX = "AKTIIA C"


def is_cuff_advertisement(name: str, service_uuids: list[str]) -> bool:
    """The cuff advertises a local name starting with ``AKTIIA C`` (only while switched on)."""
    return (name or "").upper().startswith(NAME_PREFIX)


MEASUREMENT = "a6b40002-003d-4e65-9208-08f4db958863"
STATUS = "a6b40003-003d-4e65-9208-08f4db958863"
STATUS_OK = 2


def _std_uuid(short: str) -> str:
    return f"0000{short}-0000-1000-8000-00805f9b34fb"


INFO_CHARS = {
    "battery_pct": _std_uuid("2a19"),
    "manufacturer": _std_uuid("2a29"),
    "model": _std_uuid("2a24"),
    "serial": _std_uuid("2a25"),
    "firmware": _std_uuid("2a26"),
    "hardware": _std_uuid("2a27"),
}

ERRORS = {1: "measurement error (1)", 2: "motion detected", 3: "measurement error (3)"}
RESULT_TIMEOUT_S = 120  # a measurement normally finishes well within this time


def parse_result(payload: bytes) -> dict[str, int]:
    """Decode a 4-byte result packet: dia, sys, mean pressure, pulse rate."""
    if len(payload) < 4:
        raise ValueError(f"result packet too short: {payload.hex()}")
    dia, sys_, mean, hr = payload[0], payload[1], payload[2], payload[3]
    return {"sys": sys_, "dia": dia, "map": mean, "hr": hr}
