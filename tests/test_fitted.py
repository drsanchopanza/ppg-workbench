import math

import numpy as np
import pytest

pytest.importorskip("sklearn")

from ppgwb.features import FEATURE_KEYS
from ppgwb.models.dataset import FeatureDataset
from ppgwb.models.fitted import FittedModelSet, fit_model_set


def _ds(target, n=30, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(FEATURE_KEYS)))
    y = 3.0 * X[:, list(FEATURE_KEYS).index("hr_mean")] + rng.normal(scale=0.5, size=n)
    return FeatureDataset(X, y, np.arange(n) * 600.0, list(FEATURE_KEYS), target)


def test_offset_schedule_uses_the_entry_in_force():
    ms = FittedModelSet(
        list(FEATURE_KEYS), {}, {}, [(100.0, {"sys": 130.0}), (200.0, {"sys": 125.0})]
    )
    assert ms.offset_at(50.0, "sys") == 130.0  # before the first: first entry
    assert ms.offset_at(150.0, "sys") == 130.0
    assert ms.offset_at(250.0, "sys") == 125.0
    assert ms.offset_at(250.0, "dia") is None


def test_fit_save_load_predict_roundtrip(tmp_path):
    ms = fit_model_set(
        {"sys": _ds("sys"), "dia": _ds("dia", seed=1)},
        [(0.0, {"sys": 120.0, "dia": 80.0})],
        label="test",
    )
    assert set(ms.models["sys"]) >= {"mean", "random-forest", "krr(rbf)"}
    assert all(not math.isnan(e) for e in ms.typical_error["sys"].values())
    loaded = FittedModelSet.load(ms.save(tmp_path / "m.pkl"))
    feats = dict.fromkeys(FEATURE_KEYS, 0.0)
    out = loaded.predict(feats, t_unix=1000.0)
    mean_sys = out["sys"]["mean"]
    assert abs(mean_sys - (120.0 + _ds("sys").y.mean())) < 1e-6  # offset added back
    assert set(out) == {"sys", "dia"}


def test_load_rejects_foreign_pickle(tmp_path):
    import pickle

    p = tmp_path / "x.pkl"
    p.write_bytes(pickle.dumps({"meta": {}}))
    with pytest.raises(ValueError, match="not a ppgwb model set"):
        FittedModelSet.load(p)
