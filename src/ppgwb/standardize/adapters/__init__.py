"""Device adapters: :class:`~ppgwb.devices.base.RawRecording` -> :class:`~ppgwb.PPGRecord`.

Each adapter only encodes what is specific to one device (resolution, polarity, offset,
sampling rate, channel layout). Generic steps (resampling, filtering, normalization) live in
:mod:`ppgwb.standardize.pipeline`.
"""

from __future__ import annotations

from collections.abc import Callable

from ppgwb.devices.base import RawRecording
from ppgwb.standardize.adapters import hilo_band, passthrough
from ppgwb.standardize.record import PPGRecord

ADAPTERS: dict[str, Callable[[RawRecording], PPGRecord]] = {
    "hilo_band": hilo_band.to_record,
    "example": passthrough.to_record,
}


def to_record(raw: RawRecording) -> PPGRecord:
    try:
        adapter = ADAPTERS[raw.device]
    except KeyError:
        raise KeyError(f"no adapter registered for device {raw.device!r}") from None
    return adapter(raw)
