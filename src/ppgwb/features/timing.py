"""Beat-timing features: heart rate and inter-beat-interval variability."""

from __future__ import annotations

import numpy as np

IBI_RANGE_S = (0.33, 2.0)  # plausible inter-beat intervals (~30-180 /min)
TIMING_KEYS = ("n_beats", "ibi_frac_ok", "ibi_mean_s", "hr_mean", "sdnn_ms", "rmssd_ms", "hr_cv")


def clean_ibi(onsets: np.ndarray, fs: float) -> np.ndarray:
    """Inter-beat intervals (s) with implausible and missed/double beats removed."""
    ibi = np.diff(np.asarray(onsets)) / fs
    ibi = ibi[(ibi > IBI_RANGE_S[0]) & (ibi < IBI_RANGE_S[1])]
    if len(ibi) < 3:
        return ibi
    med = np.median(ibi)
    return ibi[(ibi > 0.7 * med) & (ibi < 1.3 * med)]


def timing_features(onsets: np.ndarray, fs: float) -> dict[str, float]:
    """Heart rate and HRV from beat onsets. Keys: :data:`TIMING_KEYS`."""
    onsets = np.asarray(onsets)
    ibi = clean_ibi(onsets, fs)
    n = len(onsets)
    out: dict[str, float] = {
        "n_beats": float(n),
        "ibi_frac_ok": float(len(ibi) / max(1, n - 1)),
        "ibi_mean_s": float(np.mean(ibi)) if len(ibi) else np.nan,
        "hr_mean": 60.0 / float(np.median(ibi)) if len(ibi) else np.nan,
    }
    if len(ibi) > 2:
        hr = 60.0 / ibi
        out["sdnn_ms"] = float(np.std(ibi, ddof=1) * 1000)
        out["rmssd_ms"] = float(np.sqrt(np.mean(np.diff(ibi) ** 2)) * 1000)
        out["hr_cv"] = float(np.std(hr) / np.mean(hr))
    else:
        out["sdnn_ms"] = out["rmssd_ms"] = out["hr_cv"] = np.nan
    return out


def amplitude(filt: np.ndarray, peaks: np.ndarray, feet: np.ndarray, fs: float) -> float:
    """Median pulse amplitude on the band-passed signal: foot to its next peak within 0.6 s."""
    filt = np.asarray(filt)
    amps = []
    for f in feet:
        nxt = peaks[(peaks > f) & (peaks <= f + int(0.6 * fs))]
        if len(nxt):
            amps.append(filt[nxt[0]] - filt[f])
    return float(np.median(amps)) if amps else np.nan
