"""Pulse-wave shape vector for shape-based models.

The normalized mean pulse wave (see :mod:`ppgwb.features.morphology`) resampled to a fixed
length, concatenated with its first derivative. This is the input the manufacturer's function
effectively depends on, independent of hand-crafted features.
"""

from __future__ import annotations

import numpy as np

from ppgwb.features.beats.detect import detect_beats
from ppgwb.features.morphology import mean_beat

NPTS = 64


def shape_vector(signal: np.ndarray, fs: float, npts: int = NPTS) -> np.ndarray | None:
    """Return a ``2*npts`` vector (mean wave + derivative), or ``None`` if unavailable."""
    _, _, feet = detect_beats(signal, fs)
    w, _ = mean_beat(signal, feet, fs)
    if w is None or w.max() <= 0:
        return None
    w = np.interp(np.linspace(0, len(w) - 1, npts), np.arange(len(w)), w / w.max())
    return np.concatenate([w, np.gradient(w) * npts])
