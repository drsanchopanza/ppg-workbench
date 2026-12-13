"""The bundled example dataset must stay loadable and de-identified."""

import json
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parent.parent / "examples" / "data"


def test_example_runs_end_to_end():
    pytest.importorskip("sklearn")
    import sys

    sys.path.insert(0, str(DATA.parent))
    from run_example import load

    from ppgwb.labeling import pair_by_time
    from ppgwb.models.dataset import FeatureDataset

    records, refs = load()
    pairs = pair_by_time(records, refs, tol_s=120)
    assert len(pairs) == len(records) == 8
    ds = FeatureDataset.from_pairs(pairs, target="sys").drop_constant()
    assert len(ds) == 8 and ds.X.shape[1] > 10


def test_example_is_deidentified():
    refs = json.loads((DATA / "references.json").read_text())
    assert len(refs) == 8
    for jf in DATA.glob("sample-*.json"):
        meta = json.loads(jf.read_text())
        assert meta["subject_id"] == "subject-01"
        assert meta["device"]["firmware"] is None
        assert meta["t0"].startswith("2020-01-01")  # neutral epoch, no real date
