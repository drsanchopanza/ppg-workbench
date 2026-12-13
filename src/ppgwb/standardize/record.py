"""The common record format for PPG raw data. Specification: docs/concepts/ppg-record-format.md."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_VERSION = "0.1"


@dataclass
class ChannelInfo:
    name: str
    wavelength_nm: float | None = None  # e.g. 525 (green), 660 (red), 940 (IR); None if unknown
    site: str | None = None  # e.g. "wrist_left"


@dataclass
class DeviceInfo:
    model: str  # registry name of the reader, e.g. "hilo_band"
    firmware: str | None = None
    raw_resolution_bits: int | None = None
    raw_fs: float | None = None  # sampling rate as delivered by the device


@dataclass
class PPGRecord:
    """One contiguous PPG recording in the standard format.

    Conventions:
      * ``signal`` has shape (n_channels, n_samples), dtype float32.
      * Polarity: pulse peaks point UP (more blood volume -> larger value).
      * Amplitude is in arbitrary units (``units="a.u."``) unless a device adapter can do better.
        Amplitudes of different devices are NOT comparable without normalization.
      * ``t0`` is the start time, timezone-aware, stored as UTC.
    """

    signal: np.ndarray
    fs: float
    t0: datetime
    channels: list[ChannelInfo]
    device: DeviceInfo
    units: str = "a.u."
    record_id: str | None = None
    subject_id: str | None = None  # pseudonymous; never a real name or e-mail
    history: list[str] = field(default_factory=list)
    quality: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        sig = np.asarray(self.signal, dtype=np.float32)
        if sig.ndim == 1:
            sig = sig[np.newaxis, :]
        if sig.ndim != 2:
            raise ValueError(f"signal must be 1-D or 2-D, got shape {sig.shape}")
        self.signal = sig
        if self.fs <= 0:
            raise ValueError("fs must be positive")
        if self.t0.tzinfo is None:
            raise ValueError("t0 must be timezone-aware")
        self.t0 = self.t0.astimezone(UTC)
        if len(self.channels) != sig.shape[0]:
            raise ValueError(f"{len(self.channels)} channel infos for {sig.shape[0]} channels")

    @property
    def n_channels(self) -> int:
        return self.signal.shape[0]

    @property
    def n_samples(self) -> int:
        return self.signal.shape[1]

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.fs

    def times(self) -> np.ndarray:
        """Sample times in seconds relative to ``t0``."""
        return np.arange(self.n_samples) / self.fs

    def with_signal(self, signal: np.ndarray, fs: float | None = None, step: str | None = None):
        """Copy with a new signal (and optionally fs); ``step`` is appended to the history."""
        hist = [*self.history, step] if step else list(self.history)
        return PPGRecord(
            signal,
            fs or self.fs,
            self.t0,
            list(self.channels),
            self.device,
            self.units,
            self.record_id,
            self.subject_id,
            hist,
            dict(self.quality),
            dict(self.meta),
        )

    # --- persistence: <path>.npz (signal) + <path>.json (everything else) -------------------
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path.with_suffix(".npz"), signal=self.signal)
        header = {
            "schema_version": SCHEMA_VERSION,
            "fs": self.fs,
            "t0": self.t0.isoformat(),
            "channels": [asdict(c) for c in self.channels],
            "device": asdict(self.device),
            "units": self.units,
            "record_id": self.record_id,
            "subject_id": self.subject_id,
            "history": self.history,
            "quality": self.quality,
            "meta": self.meta,
        }
        path.with_suffix(".json").write_text(json.dumps(header, indent=2))
        return path

    @classmethod
    def load(cls, path: str | Path) -> PPGRecord:
        path = Path(path)
        header = json.loads(path.with_suffix(".json").read_text())
        with np.load(path.with_suffix(".npz")) as z:
            signal = z["signal"]
        return cls(
            signal=signal,
            fs=header["fs"],
            t0=datetime.fromisoformat(header["t0"]),
            channels=[ChannelInfo(**c) for c in header["channels"]],
            device=DeviceInfo(**header["device"]),
            units=header.get("units", "a.u."),
            record_id=header.get("record_id"),
            subject_id=header.get("subject_id"),
            history=header.get("history", []),
            quality=header.get("quality", {}),
            meta=header.get("meta", {}),
        )
