"""Build a small, de-identified example dataset from a local hilo.sqlite.

This is a one-off provenance tool, not part of the package. It reads your private database
(not in this repo), pairs band recordings with cuff measurements, strips identifiers, shifts
timestamps to a neutral epoch, and writes PPGRecord files + references.json into an output dir.

Usage:
    python examples/tools/extract_sample.py <hilo.sqlite> examples/data [--max 8] [--tol 120]

De-identification applied:
  * timestamps shifted so the first recording is 2020-01-01T00:00:00Z (relative spacing kept),
    removing real dates and time of day;
  * serial numbers, firmware, raw trailers and unknown header fields dropped;
  * a single pseudonymous subject id.
Values that remain are the PPG waveform (arbitrary units) and the cuff reference numbers.
"""

from __future__ import annotations

import argparse
import bisect
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ppgwb.standardize.record import ChannelInfo, DeviceInfo, PPGRecord

NEUTRAL_EPOCH = datetime(2020, 1, 1, tzinfo=UTC)
SUBJECT = "subject-01"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("db")
    ap.add_argument("out")
    ap.add_argument("--max", type=int, default=8)
    ap.add_argument("--tol", type=float, default=120.0)
    args = ap.parse_args()

    con = sqlite3.connect(args.db)
    trig: dict[int, list] = {}
    for ts, ch, fs, _n, blob in con.execute(
        "SELECT ts, channel, sample_rate, n_samples, samples FROM triggered_measurement "
        "ORDER BY ts, channel"
    ):
        trig.setdefault(ts, []).append((ch, fs, np.frombuffer(blob, dtype="<i4")))
    cuff = list(
        con.execute("SELECT ts, sys, dia, mean, hr FROM cuff_measurement WHERE ok = 1 ORDER BY ts")
    )
    cts = [c[0] for c in cuff]

    pairs = []
    for ts in sorted(trig):
        i = bisect.bisect_left(cts, ts)
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(cuff) and abs(cts[j] - ts) <= args.tol:
                if best is None or abs(cts[j] - ts) < abs(cuff[best][0] - ts):
                    best = j
        if best is not None:
            pairs.append((ts, trig[ts], cuff[best]))
    pairs = pairs[: args.max]
    if not pairs:
        raise SystemExit("no band/cuff pairs found")

    t0 = pairs[0][0]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    references = []
    for k, (ts, channels, cm) in enumerate(pairs, 1):
        channels.sort()
        n = min(len(s) for _, _, s in channels)
        fs = float(channels[0][1])
        signal = -np.array([s[:n] for _, _, s in channels], dtype=np.float32)  # invert -> peaks up
        shifted = NEUTRAL_EPOCH.timestamp() + (ts - t0)
        rec_id = f"sample-{k:02d}"
        rec = PPGRecord(
            signal=signal,
            fs=fs,
            t0=datetime.fromtimestamp(shifted, tz=UTC),
            channels=[ChannelInfo(name=f"ppg{i}") for i in range(len(channels))],
            device=DeviceInfo(model="hilo_band", raw_resolution_bits=24, raw_fs=fs),
            record_id=rec_id,
            subject_id=SUBJECT,
            history=["adapter:hilo_band(invert)", "example:deidentified"],
        )
        rec.save(out / rec_id)
        references.append(
            {
                "record_id": rec_id,
                "t_unix": shifted,
                "device": "hilo_cuff",
                "values": {"sys": cm[1], "dia": cm[2], "map": cm[3], "hr": cm[4]},
            }
        )
    (out / "references.json").write_text(json.dumps(references, indent=2))
    print(f"wrote {len(pairs)} records + references.json to {out}")


if __name__ == "__main__":
    main()
