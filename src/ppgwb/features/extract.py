"""Assemble the full per-recording feature vector from a :class:`~ppgwb.PPGRecord`."""

from __future__ import annotations

import math

import numpy as np

from ppgwb.features.beats.detect import detect_beats
from ppgwb.features.morphology import MORPHOLOGY_KEYS, shape_features
from ppgwb.features.timing import TIMING_KEYS, amplitude, timing_features
from ppgwb.standardize.record import PPGRecord

SIGNAL_KEYS = ("amp_filt", "signal_mean", "signal_std")
FEATURE_KEYS = (*TIMING_KEYS, *SIGNAL_KEYS, *MORPHOLOGY_KEYS)


def extract_features(signal: np.ndarray, fs: float) -> dict[str, float]:
    """Timing, amplitude and morphology features for one up-pointing PPG signal.

    Keys: :data:`FEATURE_KEYS`. Features that cannot be computed (too few beats) are NaN.
    """
    signal = np.asarray(signal, dtype=float)
    filt, peaks, feet = detect_beats(signal, fs)
    out = timing_features(feet, fs)
    out["amp_filt"] = amplitude(filt, peaks, feet, fs)
    out["signal_mean"] = float(signal.mean())
    out["signal_std"] = float(signal.std())
    out.update(shape_features(signal, feet, fs))
    return out


def time_of_day(record: PPGRecord) -> dict[str, float]:
    """Cyclic time-of-day features from ``record.t0`` (hour as sine/cosine)."""
    t = record.t0
    h = t.hour + t.minute / 60 + t.second / 3600
    return {"hour_sin": math.sin(2 * math.pi * h / 24), "hour_cos": math.cos(2 * math.pi * h / 24)}


def features_from_record(
    record: PPGRecord, channel: int = 0, with_time_of_day: bool = False
) -> dict[str, float]:
    """Full feature vector for one channel of a record.

    ``record.t0`` is UTC; time-of-day features are only meaningful if ``t0`` carries the
    local time, so they are opt-in via ``with_time_of_day``.
    """
    feats = extract_features(record.signal[channel], record.fs)
    if with_time_of_day:
        feats.update(time_of_day(record))
    return feats
