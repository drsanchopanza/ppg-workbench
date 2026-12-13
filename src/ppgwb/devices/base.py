"""Common interface for device readers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np


@dataclass
class RawRecording:
    """Data exactly as a device delivers it, before standardization.

    ``samples`` keeps the device's native integer values; interpretation (polarity, scaling,
    offset) is the job of the matching adapter in :mod:`ppgwb.standardize.adapters`.
    """

    device: str  # registry name, e.g. "hilo_band"
    t0_unix: float  # start of the recording, Unix time (UTC)
    fs: float  # sampling rate in Hz
    samples: np.ndarray  # (n_channels, n_samples) or (n_samples,)
    channel_names: list[str] = field(default_factory=lambda: ["ppg"])
    record_id: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReferenceValue:
    """A non-PPG value from a reference device (e.g. a cuff), used as a training label."""

    device: str
    t_unix: float
    values: dict[str, float]  # e.g. {"sys": ..., "dia": ..., "map": ..., "hr": ...}
    meta: dict[str, Any] = field(default_factory=dict)


class DeviceReader(ABC):
    """Base class for all device readers.

    Readers must be read-only by default: they must not delete data from a device or change
    its configuration unless the user explicitly asks for it.
    """

    name: ClassVar[str]  # registry name
    description: ClassVar[str]
    kind: ClassVar[str] = "ppg"  # "ppg" or "reference"

    @classmethod
    def matches_advertisement(cls, name: str, service_uuids: list[str]) -> bool:
        """Whether a Bluetooth advertisement (local name, advertised service UUIDs) looks like
        this device. Used by ``ppgwb scan`` to find device addresses; override in BLE readers.
        """
        return False

    @abstractmethod
    async def read(self, **options: Any) -> list[RawRecording] | list[ReferenceValue]:
        """Fetch data from the device."""
