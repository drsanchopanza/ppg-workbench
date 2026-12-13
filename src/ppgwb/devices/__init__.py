"""Device readers. One sub-package per device; see docs/devices/index.md."""

# Built-in readers register themselves on import.
from ppgwb.devices import hilo_band, hilo_cuff  # noqa: F401
from ppgwb.devices.base import DeviceReader, RawRecording
from ppgwb.devices.registry import available, get, register

__all__ = ["DeviceReader", "RawRecording", "available", "get", "register"]
