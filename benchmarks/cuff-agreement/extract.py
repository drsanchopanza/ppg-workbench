"""Build the de-identified benchmark data from a local ppgwb store (provenance tool).

Not needed to run the benchmark - the data it produced is in ``data/``. Kept so the selection
is documented and can be repeated with more readings:

    python benchmarks/cuff-agreement/extract.py \\
        --calib-window "YYYY-MM-DD HH:MM" "YYYY-MM-DD HH:MM" --test-tag check

Selection: every band recording with an OK cuff reading within ``--tol`` seconds.
Roles of the cuff readings (written to ``references.json``):

* ``calibration`` - readings inside the resting window: they set the personal offset only;
* ``test`` - readings carrying the session tag ``--test-tag``: used for nothing but scoring;
* ``train`` - all others.

De-identification: timestamps shifted so the first recording starts 2020-01-01T00:00:00Z
(spacing kept, real dates and time of day removed); device addresses, serials, firmware and
read metadata dropped; one pseudonymous subject id. What remains is the standardized PPG
waveform (arbitrary units) and the cuff numbers.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from ppgwb.devices.base import ReferenceValue
from ppgwb.io import RawStore
from ppgwb.labeling import pair_by_time
from ppgwb.standardize import to_record
from ppgwb.standardize.record import ChannelInfo, DeviceInfo, PPGRecord

NEUTRAL_EPOCH = datetime(2020, 1, 1, tzinfo=UTC).timestamp()
SUBJECT = "subject-01"
HERE = Path(__file__).parent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--db", help="ppgwb store (default: its default path)")
    ap.add_argument("--out", default=str(HERE / "data"))
    ap.add_argument("--calib-window", nargs=2, metavar=("FROM", "TO"), required=True)
    ap.add_argument("--test-tag", default="check")
    ap.add_argument("--tol", type=float, default=120.0)
    args = ap.parse_args()
    lo, hi = (datetime.fromisoformat(v).timestamp() for v in args.calib_window)

    with RawStore(Path(args.db).expanduser() if args.db else None) as store:
        records = list(store.iter("hilo_band"))
        refs = [
            ReferenceValue(r["device"], r["t_unix"], r["values"], r.get("meta", {}))
            for r in store.list_references("hilo_cuff", limit=100000)
        ]
    refs = [r for r in refs if r.meta.get("ok", True)]
    pairs = sorted(pair_by_time(records, refs, tol_s=args.tol), key=lambda p: p.record.t0_unix)
    if not pairs:
        raise SystemExit("no band/cuff pairs found")

    t_first = pairs[0].record.t0_unix
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("rec-*"):
        old.unlink()
    references = []
    for k, p in enumerate(pairs, 1):
        std = to_record(p.record)
        rec_id = f"rec-{k:02d}"
        PPGRecord(
            signal=std.signal,
            fs=std.fs,
            t0=datetime.fromtimestamp(NEUTRAL_EPOCH + p.record.t0_unix - t_first, tz=UTC),
            channels=[ChannelInfo(name=c.name) for c in std.channels],
            device=DeviceInfo(model="hilo_band", raw_resolution_bits=24, raw_fs=std.fs),
            record_id=rec_id,
            subject_id=SUBJECT,
            history=[*std.history, "benchmark:deidentified"],
        ).save(out / rec_id)
        ref = p.reference
        if ref.meta.get("tag") == args.test_tag:
            role = "test"
        elif lo <= ref.t_unix <= hi:
            role = "calibration"
        else:
            role = "train"
        references.append(
            {
                "record_id": rec_id,
                "t_unix": NEUTRAL_EPOCH + ref.t_unix - t_first,
                "device": "hilo_cuff",
                "role": role,
                "values": {k: ref.values[k] for k in ("sys", "dia") if k in ref.values},
            }
        )
    (out / "references.json").write_text(json.dumps(references, indent=2) + "\n")
    roles = {r: sum(x["role"] == r for x in references) for r in ("calibration", "train", "test")}
    print(f"wrote {len(pairs)} recordings to {out}: {roles}")


if __name__ == "__main__":
    main()
