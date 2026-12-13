"""Generic, device-independent processing steps on :class:`~ppgwb.PPGRecord`.

Every step returns a new record and appends itself to ``record.history``, so a processed
record documents how it was produced.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import butter, detrend, resample_poly, sosfiltfilt

from ppgwb.standardize.record import PPGRecord

DEFAULT_FS = 100.0


def resample(rec: PPGRecord, fs: float = DEFAULT_FS) -> PPGRecord:
    if np.isclose(rec.fs, fs):
        return rec
    frac = Fraction(fs / rec.fs).limit_denominator(1000)
    sig = resample_poly(rec.signal, frac.numerator, frac.denominator, axis=1)
    return rec.with_signal(sig, fs=fs, step=f"resample(fs={fs:g})")


def remove_baseline(rec: PPGRecord) -> PPGRecord:
    return rec.with_signal(detrend(rec.signal, axis=1), step="detrend(linear)")


def bandpass(
    rec: PPGRecord, low_hz: float = 0.5, high_hz: float = 8.0, order: int = 4
) -> PPGRecord:
    sos = butter(order, [low_hz, high_hz], btype="band", fs=rec.fs, output="sos")
    sig = sosfiltfilt(sos, rec.signal, axis=1)
    return rec.with_signal(sig, step=f"bandpass({low_hz:g}-{high_hz:g} Hz, order={order})")


def zscore(rec: PPGRecord) -> PPGRecord:
    """Per-channel z-normalization, makes amplitudes of different devices comparable in scale."""
    mu = rec.signal.mean(axis=1, keepdims=True)
    sd = rec.signal.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    return rec.with_signal((rec.signal - mu) / sd, step="zscore")


def standard_pipeline(rec: PPGRecord, fs: float = DEFAULT_FS) -> PPGRecord:
    """Default chain for feature extraction: resample -> detrend -> z-score (no band-pass)."""
    return zscore(remove_baseline(resample(rec, fs)))
