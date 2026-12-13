import asyncio

import pytest

from ppgwb.devices.base import ReferenceValue
from ppgwb.devices.hilo_cuff import ble
from ppgwb.devices.hilo_cuff.protocol import INFO_CHARS, MEASUREMENT, STATUS, parse_result
from ppgwb.devices.hilo_cuff.reader import measurement_to_reference
from ppgwb.io import RawStore


def test_parse_result():
    # bytes: dia, sys, map, hr
    assert parse_result(bytes([80, 120, 93, 62])) == {"sys": 120, "dia": 80, "map": 93, "hr": 62}
    with pytest.raises(ValueError):
        parse_result(b"\x01")


class FakeCuff:
    def __init__(self, result=bytes([80, 120, 93, 62]), status=2):
        self.result, self.status = result, status
        self._cb = None

    async def read_gatt_char(self, char):
        if char == STATUS:
            return bytes([self.status])
        if char == INFO_CHARS["serial"]:
            return b"SN-TEST"
        if char == INFO_CHARS["battery_pct"]:
            return bytes([90])
        return b""

    async def start_notify(self, char, cb):
        assert char == MEASUREMENT
        asyncio.get_running_loop().call_soon(cb, char, bytearray(self.result))

    async def stop_notify(self, char):
        pass


def test_measure_ok_and_reference():
    m = asyncio.run(ble.measure(FakeCuff()))
    assert m.ok and m.values["sys"] == 120 and m.info["serial"] == "SN-TEST"
    ref = measurement_to_reference(m)
    assert ref.device == "hilo_cuff" and ref.values["dia"] == 80.0 and ref.meta["ok"]


def test_measure_error_status():
    m = asyncio.run(ble.measure(FakeCuff(result=bytes([2, 0, 0, 0]), status=2)))  # status ok but..
    assert m.values["dia"] == 2
    m2 = asyncio.run(ble.measure(FakeCuff(result=bytes([2, 0, 0, 0]), status=1)))
    assert not m2.ok


def test_reference_store_roundtrip(tmp_path):
    refs = [
        ReferenceValue(
            "hilo_cuff", 1_800_000_000.0, {"sys": 120.0, "dia": 80.0, "hr": 62.0}, meta={"ok": True}
        )
    ]
    with RawStore(tmp_path / "s.sqlite") as store:
        assert store.add_references(refs) == 1
        assert store.add_references(refs) == 0  # idempotent by device + time
        listed = store.list_references("hilo_cuff")
        assert listed[0]["values"]["sys"] == 120.0 and listed[0]["ok"] == 1
