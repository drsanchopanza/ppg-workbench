"""Pass-through adapter for data that is already standardized (pulse peaks up, a.u.)."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from ppgwb.devices.base import RawRecording
from ppgwb.standardize.record import ChannelInfo, DeviceInfo, PPGRecord


def to_record(raw: RawRecording) -> PPGRecord:
    return PPGRecord(
        signal=np.asarray(raw.samples, dtype=np.float32),
        fs=raw.fs,
        t0=datetime.fromtimestamp(raw.t0_unix, tz=UTC),
        channels=[ChannelInfo(name=n) for n in raw.channel_names],
        device=DeviceInfo(model=raw.device),
        record_id=raw.record_id,
        history=["adapter:passthrough"],
    )
