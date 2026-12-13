"""Collection readiness: is the stored band+cuff data good enough to train on yet?

The recurring trap is collecting measurements that only *look* like data: too few, bunched into
one short window, with no spread in the reference value, or from poor-quality PPG. None of that
is visible until modelling fails. This computes it up front, so you can keep collecting toward
useful data instead of discovering the gap later.

Works entirely on stored recordings and cuff reference values.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

import numpy as np

from ppgwb.devices.base import RawRecording, ReferenceValue
from ppgwb.features import signal_quality
from ppgwb.labeling import pair_by_time
from ppgwb.standardize import to_record

# Heuristics, not hard rules - guidance for how much variation a single-subject set needs.
QUALITY_FLOOR = 0.80  # template_match below this = a doubtful pulse
MIN_USABLE_PAIRS = 20  # fewer than this and blocked CV says little
MIN_TARGET_SD = 6.0  # mmHg; without spread there is no trend to learn


def record_quality(rec: RawRecording) -> float:
    """``template_match`` of the standardized first channel (higher = cleaner pulse)."""
    r = to_record(rec)
    sig = r.signal[0] if r.signal.ndim == 2 else r.signal
    return signal_quality(sig, r.fs)["template_match"]


@dataclass
class Coverage:
    n_pairs: int
    n_usable: int
    n_low_quality: int
    n_failed_cuff: int
    target: str
    target_min: float | None
    target_max: float | None
    target_sd: float | None
    quality_median: float | None
    span_days: float
    n_days: int

    def verdict(self) -> list[str]:
        """Plain readiness notes: what is fine, what is still thin."""
        notes = []
        if self.n_usable < MIN_USABLE_PAIRS:
            notes.append(
                f"few usable pairs ({self.n_usable} < {MIN_USABLE_PAIRS}): collect more sessions."
            )
        if self.target_sd is not None and self.target_sd < MIN_TARGET_SD:
            notes.append(
                f"little spread in {self.target} (sd {self.target_sd:.1f} < "
                f"{MIN_TARGET_SD:.0f} mmHg): collect across different times/states, "
                "not all at once."
            )
        if self.n_days < 3:
            notes.append(f"only {self.n_days} day(s): spread collection over more days.")
        if self.n_low_quality:
            notes.append(
                f"{self.n_low_quality} low-quality recording(s) excluded "
                "(keep the band-arm still, snug fit)."
            )
        if not notes:
            notes.append(
                "looks sufficient to start a method comparison (still single-subject, "
                "not a validation)."
            )
        return notes


def coverage(
    records: list[RawRecording],
    references: list[ReferenceValue],
    target: str = "sys",
    tol_s: float = 120.0,
    quality_floor: float = QUALITY_FLOOR,
) -> Coverage:
    """Summarize how much *usable* paired data exists (cuff ok, decent PPG, with spread)."""
    pairs = pair_by_time(records, references, tol_s=tol_s)
    targets, quals, times = [], [], []
    n_low, n_failed = 0, 0
    for p in pairs:
        if not p.reference.meta.get("ok", True) or target not in p.reference.values:
            n_failed += 1
            continue
        q = record_quality(p.record)
        quals.append(q)
        if np.isnan(q) or q < quality_floor:
            n_low += 1
            continue
        targets.append(p.reference.values[target])
        times.append(p.record.t0_unix)
    t_all = [p.record.t0_unix for p in pairs]
    span = (max(t_all) - min(t_all)) / 86400.0 if t_all else 0.0
    n_days = len({round(t // 86400) for t in t_all})
    good_q = [q for q in quals if not np.isnan(q)]
    return Coverage(
        n_pairs=len(pairs),
        n_usable=len(targets),
        n_low_quality=n_low,
        n_failed_cuff=n_failed,
        target=target,
        target_min=min(targets) if targets else None,
        target_max=max(targets) if targets else None,
        target_sd=statistics.pstdev(targets) if len(targets) > 1 else None,
        quality_median=statistics.median(good_q) if good_q else None,
        span_days=span,
        n_days=n_days,
    )
