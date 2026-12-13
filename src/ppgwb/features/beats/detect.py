"""Beat detection on a standardized PPG signal (pulse peaks pointing up).

Timing path: band-pass 0.5-8 Hz, then MSPTDfast v2 (Charlton 2025). Returns the band-passed
signal together with peak and onset (foot) indices.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt

from ppgwb.features.beats.msptdfast import msptdfast

TIMING_BAND_HZ = (0.5, 8.0)


def bandpass_timing(
    signal: np.ndarray, fs: float, band: tuple[float, float] = TIMING_BAND_HZ, order: int = 3
) -> np.ndarray:
    b, a = butter(order, list(band), btype="bandpass", fs=fs)
    return filtfilt(b, a, np.asarray(signal, dtype=float))


def detect_beats(signal: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (band-passed signal, peak indices, onset/foot indices)."""
    filt = bandpass_timing(signal, fs)
    peaks, feet = msptdfast(filt, fs)
    return filt, peaks, feet
