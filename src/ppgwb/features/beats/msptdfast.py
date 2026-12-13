"""
MSPTDfast v2 - PPG beat detection, Python port.

Original (MATLAB): msptdfastv2_beat_detector.m from https://github.com/peterhcharlton/ppg-beats
Reference: P. H. Charlton et al., "The MSPTDfast photoplethysmography beat detection algorithm:
design, benchmarking, and open-source distribution", Physiol. Meas. 46(3):035002, 2025.

Port: follows the MATLAB code (v2 options: 6 s windows, 20 % overlap, downsampling to 20 Hz,
reduced scales from 30/min), scalogram vectorized.
Deliberate deviations:
  * 0-based indices; an index j in the downsampled signal maps to j*ds
    (MATLAB: j1*ds with 1-based j1, i.e. ~ds-1 samples offset; the subsequent
    +/- 50 ms refinement compensates for both).
  * Window edges are clipped during refinement instead of raising an index error.
  * Empty scale set (lambda < first plausible scale) -> no beats instead of "all samples".

Expects pulse peaks pointing UP (true for any standardized PPGRecord).

-----------------------------------------------------------------------------------------
MIT License - Copyright (c) 2024 Peter H. Charlton
Permission is hereby granted, free of charge, to any person obtaining a copy of this software
and associated documentation files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

import math

import numpy as np
from scipy.signal import detrend

WIN_LEN_S = 6
WIN_OVERLAP = 0.2
DS_FREQ = 20
PLAUS_HR_BPM = (30, 200)


def _local_maxima_scalogram(x, max_scale, peaks=True):
    """m[k-1, j] = True if x[j] is greater (smaller) than both x[j-k] and x[j+k]."""
    n = len(x)
    m = np.zeros((max_scale, n), dtype=bool)
    for k in range(1, max_scale + 1):
        if 2 * k >= n:
            break
        c, left, right = x[k : n - k], x[: n - 2 * k], x[2 * k :]
        m[k - 1, k : n - k] = (c > left) & (c > right) if peaks else (c < left) & (c < right)
    return m


def _msptd(x, fs):
    """Core: multi-scale peak & trough detection for one window. Returns (peaks, troughs)."""
    n = len(x)
    L = math.ceil(n / 2) - 1
    if L < 1:
        return np.array([], int), np.array([], int)
    scales = np.arange(1, L + 1)
    scale_freq = (L / scales) / (n / fs)
    inc = scale_freq >= PLAUS_HR_BPM[0] / 60.0  # only scales with a plausible heart rate
    if not inc.any():
        return np.array([], int), np.array([], int)
    max_scale = int(np.nonzero(inc)[0][-1]) + 1
    first = int(np.nonzero(inc)[0][0]) + 1
    x = detrend(x)
    out = []
    for peaks in (True, False):
        m = _local_maxima_scalogram(x, max_scale, peaks)
        lam = int(np.argmax(m.sum(axis=1))) + 1  # scale with the most local extrema
        if lam < first:
            out.append(np.array([], int))
            continue
        sub = m[first - 1 : lam, :]
        out.append(np.nonzero(sub.all(axis=0))[0])
    return out[0], out[1]


def msptdfast(sig, fs):
    """
    Beat detection with MSPTDfast v2.
    sig : 1-D signal (pulse peaks pointing up), fs : sampling rate [Hz]
    Returns (peaks, onsets) as sorted index arrays into sig.
    """
    sig = np.asarray(sig, dtype=float)
    n = len(sig)
    w = int(WIN_LEN_S * fs)
    if n <= w:
        windows = [(0, n)]
    else:
        off = round(w * (1 - WIN_OVERLAP))
        windows = [(s, s + w + 1) for s in range(0, n - w, off)]
        if windows[-1][1] < n:
            windows.append((n - w - 1, n))
    ds = int(fs // DS_FREQ) if fs > DS_FREQ else 1
    rel_fs = fs / ds
    tol_durn = 0.2 if rel_fs < 10 else 0.1 if rel_fs < 20 else 0.05
    tol = math.ceil(fs * tol_durn)

    peaks, onsets = [], []
    for s0, s1 in windows:
        win = sig[s0:s1]
        p, t = _msptd(win[::ds], rel_fs)
        for idx, store, fn in ((p, peaks, np.argmax), (t, onsets, np.argmin)):
            for j in idx * ds:
                a, b = max(0, j - tol), min(len(win), j + tol + 1)
                store.append(s0 + a + int(fn(win[a:b])))
    return np.unique(peaks).astype(int), np.unique(onsets).astype(int)
