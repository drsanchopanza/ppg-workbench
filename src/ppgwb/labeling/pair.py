"""Pair PPG recordings with reference values by nearest timestamp.

Both timestamps are Unix time (UTC) read from the devices, so pairing is a direct time match
without any timezone conversion. Intended for the cuff/band comparison: each PPG recording
gets the reference value measured closest to it in time, within a tolerance.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

from ppgwb.devices.base import RawRecording, ReferenceValue


@dataclass
class Pair:
    record: RawRecording
    reference: ReferenceValue
    dt_s: float  # reference time minus recording time, seconds


def pair_by_time(
    records: list[RawRecording], references: list[ReferenceValue], tol_s: float = 120.0
) -> list[Pair]:
    """For each recording, the nearest reference within ``tol_s`` seconds. Unmatched are dropped.

    A reference may match several recordings (e.g. one cuff value for a short burst of PPG).
    Values averaged over a period (``meta["kind"] == "interval"``) are never paired.
    """
    refs = sorted(
        (r for r in references if r.meta.get("kind") != "interval"), key=lambda r: r.t_unix
    )
    times = [r.t_unix for r in refs]
    pairs: list[Pair] = []
    for rec in records:
        t = rec.t0_unix
        i = bisect.bisect_left(times, t)
        best, best_dt = None, None
        for j in (i - 1, i):
            if 0 <= j < len(refs):
                dt = refs[j].t_unix - t
                if abs(dt) <= tol_s and (best_dt is None or abs(dt) < abs(best_dt)):
                    best, best_dt = refs[j], dt
        if best is not None and best_dt is not None:
            pairs.append(Pair(rec, best, best_dt))
    return pairs
