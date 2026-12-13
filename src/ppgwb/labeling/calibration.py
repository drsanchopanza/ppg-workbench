"""Personal calibration offset from reference (cuff) measurements.

A person's absolute level (e.g. a resting ``sys`` around 135 vs 118) is a large, person-specific
constant. A model learns the *trend* more easily if that constant is removed first: predict the
**residual over a personal baseline**, then add the baseline back to recover an absolute value.

The baseline here is estimated directly from cuff reference values read over Bluetooth.

**Avoid leakage.** The offset must be a baseline from a *separate* calibration window, never the
same measurement you are trying to predict: subtracting a value from itself trivially yields
zero. Use :func:`split_calibration` to hold out a calibration window, estimate the offset on it
with :func:`personal_offset`, and form residuals on the *remaining* references (or on another
target, e.g. a band-derived one) with :func:`subtract_offset`.
"""

from __future__ import annotations

import statistics

from ppgwb.devices.base import ReferenceValue

DEFAULT_KEYS = ("sys", "dia")


def split_calibration(
    references: list[ReferenceValue],
    n_cal: int | None = None,
    cal_until_unix: float | None = None,
    window: tuple[float, float] | None = None,
) -> tuple[list[ReferenceValue], list[ReferenceValue]]:
    """Split references into (calibration, trend) by time, so the offset is estimated separately.

    Give exactly one of:

    * ``n_cal`` - the earliest ``n_cal`` references are the calibration window;
    * ``cal_until_unix`` - every reference at or before that time;
    * ``window`` - a ``(start_unix, end_unix)`` resting window; references inside it are the
      calibration set, the rest are the trend. Use this to anchor the baseline on a deliberate
      resting period rather than on whatever readings happen to be earliest.
    """
    if sum(x is not None for x in (n_cal, cal_until_unix, window)) != 1:
        raise ValueError("set exactly one of n_cal, cal_until_unix, window")
    ordered = sorted(references, key=lambda r: r.t_unix)
    if n_cal is not None:
        if not 0 < n_cal < len(ordered):
            raise ValueError(f"n_cal must be in 1..{len(ordered) - 1}, got {n_cal}")
        return ordered[:n_cal], ordered[n_cal:]
    if window is not None:
        start, end = window
        cal = [r for r in ordered if start <= r.t_unix <= end]
        trend = [r for r in ordered if not (start <= r.t_unix <= end)]
    else:
        until = float(cal_until_unix)  # type: ignore[arg-type]  # exactly one is set, see above
        cal = [r for r in ordered if r.t_unix <= until]
        trend = [r for r in ordered if r.t_unix > until]
    if not cal or not trend:
        raise ValueError("the calibration window leaves one side empty")
    return cal, trend


def personal_offset(
    calibration_refs: list[ReferenceValue],
    keys: tuple[str, ...] = DEFAULT_KEYS,
    *,
    window: tuple[float, float] | None = None,
    min_n: int = 1,
) -> dict[str, float]:
    """Median of each key over the calibration references - the personal baseline.

    A single cuff reading is a noisy anchor (white-coat effect, posture, time of day). Pass a
    ``window`` of ``(start_unix, end_unix)`` to keep only readings taken during a deliberate
    resting period, and ``min_n`` to require at least that many readings in it, so the baseline is
    a robust median rather than one fragile measurement. Keys with no values are omitted.
    """
    refs = calibration_refs
    if window is not None:
        start, end = window
        refs = [r for r in refs if start <= r.t_unix <= end]
    if len(refs) < max(min_n, 1):
        raise ValueError(
            f"only {len(refs)} calibration reference(s)"
            + (" in the window" if window is not None else "")
            + f"; need at least {max(min_n, 1)}"
        )
    offset: dict[str, float] = {}
    for key in keys:
        vals = [r.values[key] for r in refs if key in r.values]
        if vals:
            offset[key] = float(statistics.median(vals))
    return offset


def subtract_offset(
    references: list[ReferenceValue], offset: dict[str, float], keys: tuple[str, ...] = DEFAULT_KEYS
) -> list[ReferenceValue]:
    """Return references with each calibrated key replaced by its residual over ``offset``.

    Keys in ``keys`` that are absent from ``offset`` are left unchanged; keys outside ``keys``
    (e.g. ``hr``) always pass through. Records the baseline used in ``meta['calibration_offset']``.
    """
    out: list[ReferenceValue] = []
    for r in references:
        new = dict(r.values)
        for key in keys:
            if key in offset and key in new:
                new[key] = new[key] - offset[key]
        meta = dict(r.meta)
        meta["calibration_offset"] = {k: offset[k] for k in keys if k in offset}
        out.append(ReferenceValue(r.device, r.t_unix, new, meta))
    return out
