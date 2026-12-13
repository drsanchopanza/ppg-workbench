from ppgwb.devices.hilo_band.protocol import RAW_DATA_SERVICE
from ppgwb.devices.scan import classify

BAND_SERVICES = ["0000180f-0000-1000-8000-00805f9b34fb", RAW_DATA_SERVICE]


def test_band_recognized_by_advertised_service_even_if_renamed():
    assert classify("SOME NEW NAME", BAND_SERVICES) == ["hilo_band"]


def test_band_service_match_is_case_insensitive():
    assert classify("", [RAW_DATA_SERVICE.upper()]) == ["hilo_band"]


def test_band_recognized_by_name_when_no_services_reported():
    assert classify("AKTIIA P0000000000", []) == ["hilo_band"]


def test_cuff_recognized_by_name():
    assert classify("AKTIIA C0000000000", []) == ["hilo_cuff"]


def test_unrelated_devices_are_ignored():
    assert classify("Eve Thermo 0000", []) == []
    assert classify("", ["0000fe07-0000-1000-8000-00805f9b34fb"]) == []
