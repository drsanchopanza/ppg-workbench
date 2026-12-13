"""Adapter for the Hilo band: 24-bit signed samples, 100 Hz, pulse peaks pointing DOWN."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from ppgwb.devices.base import RawRecording
from ppgwb.standardize.record import ChannelInfo, DeviceInfo, PPGRecord

RAW_RESOLUTION_BITS = 24


def to_record(raw: RawRecording) -> PPGRecord:
    samples = np.atleast_2d(np.asarray(raw.samples, dtype=np.float64))
    signal = -samples  # raw signal is inverted: invert so pulse peaks point up
    channels = [ChannelInfo(name=n, site=raw.meta.get("site")) for n in raw.channel_names]
    return PPGRecord(
        signal=signal.astype(np.float32),
        fs=raw.fs,
        t0=datetime.fromtimestamp(raw.t0_unix, tz=UTC),
        channels=channels,
        device=DeviceInfo(
            model="hilo_band",
            firmware=raw.meta.get("firmware"),
            raw_resolution_bits=RAW_RESOLUTION_BITS,
            raw_fs=raw.fs,
        ),
        record_id=raw.record_id,
        history=["adapter:hilo_band(invert)"],
        quality={"complete": raw.meta.get("complete", True)},
    )
