"""Signal quality indices (SQI) for a standardized PPG signal (pulse peaks pointing up).

These are simple, well-known indices for screening recordings before feature extraction or
model training. They are descriptive, not a medical judgement.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import skew

from ppgwb.features.beats.detect import detect_beats
from ppgwb.features.morphology import mean_beat
from ppgwb.features.timing import clean_ibi

QUALITY_KEYS = ("skewness_sqi", "template_match", "beat_fraction")


def skewness_sqi(signal: np.ndarray) -> float:
    """Skewness of the signal. A higher value indicates better PPG quality (Elgendi 2016)."""
    return float(skew(np.asarray(signal, dtype=float)))


def template_match(signal: np.ndarray, feet: np.ndarray, fs: float) -> float:
    """Mean Pearson correlation of individual beats with the ensemble-average beat.

    Near 1 means the beats are consistent; low or NaN means an irregular or noisy recording.
    """
    w, beats = mean_beat(signal, feet, fs)
    if w is None:
        return float("nan")
    return float(np.nanmean([np.corrcoef(bt, w)[0, 1] for bt in beats]))


def beat_fraction(feet: np.ndarray, fs: float) -> float:
    """Fraction of inter-beat intervals that are physiologically plausible."""
    feet = np.asarray(feet)
    n = max(1, len(feet) - 1)
    return float(len(clean_ibi(feet, fs)) / n)


def signal_quality(signal: np.ndarray, fs: float) -> dict[str, float]:
    """All SQIs for one signal. Keys: :data:`QUALITY_KEYS`."""
    signal = np.asarray(signal, dtype=float)
    filt, _, feet = detect_beats(signal, fs)
    return {
        "skewness_sqi": skewness_sqi(filt),
        "template_match": template_match(signal, feet, fs),
        "beat_fraction": beat_fraction(feet, fs),
    }
