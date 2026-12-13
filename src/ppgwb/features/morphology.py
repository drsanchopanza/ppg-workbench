"""Pulse-wave morphology: ensemble-average beat and shape features.

A mild 12 Hz low-pass is applied, each beat is segmented foot-to-foot and linearly detrended
(baseline removed, shape kept), beats are resampled to a common length and averaged. Shape
features are computed on the normalized mean wave.

Split widths (st/dt/dtst at several heights) follow Thambiraj et al. 2020.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
from scipy.signal import butter, filtfilt
from scipy.stats import kurtosis, skew

SHAPE_LOWPASS_HZ = 12.0
LEVELS = (0.10, 0.25, 0.33, 0.50, 0.66, 0.75)  # heights for split widths

_SPLIT_KEYS = [
    f"{p}{round(v * 100):02d}{s}"
    for v in LEVELS
    for p, s in (("st", "_s"), ("dt", "_s"), ("dtst", ""))
]
MORPHOLOGY_KEYS = (
    "t_rise_s",
    "rise_frac",
    "slope_max_n",
    "w25_s",
    "w50_s",
    "w75_s",
    "t_decay50_s",
    "t_dia_s",
    "area_sys_frac",
    "skew",
    "kurt",
    "apg_ba",
    "apg_ea",
    "quality",
    *_SPLIT_KEYS,
)


def lowpass_shape(
    signal: np.ndarray, fs: float, cutoff: float = SHAPE_LOWPASS_HZ, order: int = 3
) -> np.ndarray:
    b, a = butter(order, cutoff, btype="lowpass", fs=fs)
    return filtfilt(b, a, np.asarray(signal, dtype=float))


def mean_beat(signal: np.ndarray, feet: np.ndarray, fs: float):
    """Low-pass, segment foot-to-foot, linearly detrend, resample to median length, average.

    Returns ``(mean_wave, beats)`` or ``(None, None)`` if there are too few clean beats.
    """
    feet = np.asarray(feet, dtype=int)
    lp = lowpass_shape(signal, fs)
    if len(feet) < 4:
        return None, None
    n = int(np.median(np.diff(feet)))
    if n < 2:
        return None, None
    beats = []
    for f0, f1 in pairwise(feet):
        length = f1 - f0
        if length < 0.6 * n or length > 1.5 * n:
            continue  # outlier (missed / double beat)
        seg = lp[f0 : f1 + 1]
        seg = seg - np.linspace(seg[0], seg[-1], len(seg))  # remove baseline
        seg = np.interp(np.linspace(0, len(seg) - 1, n), np.arange(len(seg)), seg)
        beats.append(seg)
    if len(beats) < 3:
        return None, None
    stack = np.array(beats)
    return stack.mean(axis=0), stack


def width_at(w: np.ndarray, frac: float, fs: float) -> float:
    """Width of the wave above ``frac`` * maximum, in seconds."""
    above = np.where(w >= frac * w.max())[0]
    return (above[-1] - above[0]) / fs if len(above) else np.nan


def split_widths(wn: np.ndarray, ip: int, fs: float) -> dict[str, float]:
    """For each height v: st = rise time crossing v up to the peak, dt = peak down to v,
    and their ratio dt/st (linearly interpolated crossings)."""
    res: dict[str, float] = {}
    for v in LEVELS:
        tag = f"{round(v * 100):02d}"
        st = dt = np.nan
        below = np.where(wn[: ip + 1] < v)[0]
        if len(below):
            i = below[-1]  # wn[i] < v <= wn[i+1]
            frac = (v - wn[i]) / (wn[i + 1] - wn[i]) if wn[i + 1] != wn[i] else 0.0
            st = (ip - (i + frac)) / fs
        after = np.where(wn[ip:] < v)[0]
        if len(after):
            j = ip + after[0]  # wn[j-1] >= v > wn[j]
            frac = (wn[j - 1] - v) / (wn[j - 1] - wn[j]) if wn[j - 1] != wn[j] else 0.0
            dt = (j - 1 + frac - ip) / fs
        res[f"st{tag}_s"] = st
        res[f"dt{tag}_s"] = dt
        res[f"dtst{tag}"] = dt / st if st and st > 0 and not np.isnan(dt) else np.nan
    return res


def shape_features(signal: np.ndarray, feet: np.ndarray, fs: float) -> dict[str, float]:
    """Morphology features from the mean pulse wave. Keys: :data:`MORPHOLOGY_KEYS`."""
    w, beats = mean_beat(signal, feet, fs)
    if w is None or w.max() <= 0:
        return dict.fromkeys(MORPHOLOGY_KEYS, np.nan)
    n = len(w)
    wn = w / w.max()
    ip = int(np.argmax(wn))
    out: dict[str, float] = {
        "t_rise_s": ip / fs,
        "rise_frac": ip / n,
        "slope_max_n": float(np.max(np.gradient(wn)) * fs),  # 1/s
        "t_dia_s": (n - 1 - ip) / fs,  # peak -> next foot
    }
    out["w25_s"], out["w50_s"], out["w75_s"] = (width_at(wn, f, fs) for f in (0.25, 0.5, 0.75))
    after = np.where(wn[ip:] <= 0.5)[0]
    out["t_decay50_s"] = after[0] / fs if len(after) else np.nan
    out.update(split_widths(wn, ip, fs))
    pos = np.clip(wn, 0, None)
    out["area_sys_frac"] = float(pos[: ip + 1].sum() / pos.sum()) if pos.sum() > 0 else np.nan
    out["skew"] = float(skew(wn))
    out["kurt"] = float(kurtosis(wn))
    # acceleration plethysmogram (2nd derivative): a = first max, b = following min, e = later max
    acc = np.gradient(np.gradient(wn))
    ia = int(np.argmax(acc[: max(ip + int(0.1 * fs), 5)]))
    a = acc[ia]
    ib = ia + int(np.argmin(acc[ia : ia + int(0.25 * fs)])) if ia + 2 < n else ia
    b = acc[ib]
    rest = acc[ib + int(0.05 * fs) : int(0.75 * n)]
    e = rest.max() if len(rest) else np.nan
    out["apg_ba"] = float(b / a) if a > 0 else np.nan
    out["apg_ea"] = float(e / a) if a > 0 else np.nan
    out["quality"] = float(np.nanmean([np.corrcoef(bt, w)[0, 1] for bt in beats]))
    return out
