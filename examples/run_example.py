"""Run the full chain on the bundled example data: load, pair, features, cross-validate.

    python examples/run_example.py
    python examples/run_example.py --references examples/data/references.csv   # values from a CSV

Needs the ml extra:  pip install -e ".[ml]"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ppgwb import PPGRecord
from ppgwb.devices.base import RawRecording, ReferenceValue
from ppgwb.labeling import pair_by_time, read_reference_csv
from ppgwb.models.dataset import FeatureDataset
from ppgwb.models.train import cross_validate

DATA = Path(__file__).parent / "data"


def load(references_csv: Path | None = None) -> tuple[list[RawRecording], list[ReferenceValue]]:
    records = []
    for jf in sorted(DATA.glob("sample-*.json")):
        rec = PPGRecord.load(jf.with_suffix(""))
        # wrap back into a RawRecording so the normal pipeline applies (already standardized)
        records.append(
            RawRecording(
                device="example",
                t0_unix=rec.t0.timestamp(),
                fs=rec.fs,
                samples=rec.signal,
                channel_names=[c.name for c in rec.channels],
                record_id=rec.record_id,
                meta={"standardized": True},
            )
        )
    if references_csv is not None:  # the format of 'ppgwb import-references'
        return records, read_reference_csv(references_csv)
    refs = [
        ReferenceValue(device=r["device"], t_unix=r["t_unix"], values=r["values"])
        for r in json.loads((DATA / "references.json").read_text())
    ]
    return records, refs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--references", type=Path, help="reference values as CSV instead of JSON")
    records, refs = load(ap.parse_args().references)
    pairs = pair_by_time(records, refs, tol_s=120)
    print(f"{len(records)} recordings, {len(refs)} references, {len(pairs)} pairs")
    for target in ("sys", "dia"):
        ds = FeatureDataset.from_pairs(pairs, target=target).drop_constant()
        print(
            f"\ntarget '{target}': mean {ds.y.mean():.1f}, sd {ds.y.std():.1f} mmHg "
            f"({len(ds)} pairs, {len(ds.feature_names)} features)"
        )
        for name, res in cross_validate(ds, n_blocks=4).items():
            b = res["blocks"]
            print(f"  {name:16s} MAE {b['mae']:5.2f}  r {b['r']:5.2f}  varR {b['var_ratio']:4.2f}")
    print("\nDemo only - 8 single-subject pairs, not a validation. See DISCLAIMER.md.")


if __name__ == "__main__":
    main()
