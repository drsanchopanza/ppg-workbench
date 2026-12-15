import numpy as np
import pytest

from ppgwb.labeling import pair_by_time
from ppgwb.models import (
    ConstantRegressor,
    FeatureDataset,
    blocked_time_splits,
    cv_predict,
    evaluate,
)
from ppgwb.models.interpret import group_columns, permutation_importance
from ppgwb.models.shape import shape_vector


def test_pair_by_time_nearest_within_tolerance():
    from ppgwb.devices.base import RawRecording, ReferenceValue

    recs = [
        RawRecording("d", t, 100.0, np.zeros(10), record_id=f"d:{t}") for t in (1000, 2000, 3000)
    ]
    refs = [ReferenceValue("c", 1005, {"sys": 120}), ReferenceValue("c", 2500, {"sys": 130})]
    pairs = pair_by_time(recs, refs, tol_s=60)
    assert len(pairs) == 1 and pairs[0].record.t0_unix == 1000 and pairs[0].dt_s == 5
    # wider tolerance also pairs the 2000 and 3000 recordings with the 2500 reference
    assert len(pair_by_time(recs, refs, tol_s=600)) == 3


def test_shape_vector(synthetic_ppg):
    sig, fs, _ = synthetic_ppg
    v = shape_vector(sig, fs)
    assert v is not None and v.shape == (128,)
    assert 0.9 < v[:64].max() <= 1.0  # normalized mean wave


def test_evaluate_and_cv_predict():
    from sklearn.model_selection import KFold

    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 3))
    y = X[:, 0] * 2 + 0.1 * rng.standard_normal(40)
    from sklearn.linear_model import LinearRegression

    pred = cv_predict(LinearRegression(), X, y, KFold(5, shuffle=False))
    m = evaluate(pred, y)
    assert m["mae"] < 0.3 and m["r"] > 0.95 and 0.8 < m["var_ratio"] < 1.2
    # constant predictor: flat, zero correlation
    m0 = evaluate(ConstantRegressor().fit(X, y).predict(X), y)
    assert m0["var_ratio"] == pytest.approx(0.0)


def test_group_columns_cover_all():
    names = ["hr_mean", "amp_filt", "mystery1", "mystery2"]
    groups = group_columns(names)
    all_cols = sorted(c for cols in groups.values() for c in cols)
    assert all_cols == [0, 1, 2, 3] and "other" in groups


def _synthetic_dataset(n=40, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * 100.0
    x = rng.standard_normal((n, 4))
    y = 120 + 8 * x[:, 0] + rng.standard_normal(n)
    return FeatureDataset(x, y, t, ["hr_mean", "f1", "f2", "f3"], "sys")


def test_permutation_importance_finds_signal():
    from sklearn.linear_model import LinearRegression

    from ppgwb.models.baselines import ConstantRegressor  # noqa: F401

    ds = _synthetic_dataset()
    _base, imp = permutation_importance(
        LinearRegression(), ds.X, ds.y, [[0], [1], [2], [3]], ds.t, n_blocks=5, repeats=5
    )
    assert np.argmax(imp) == 0 and imp[0] > imp[1]  # feature 0 carries the signal


def test_blocked_splits_are_contiguous_in_time():
    ds = _synthetic_dataset()
    for _, te in blocked_time_splits(ds.t, 5):
        times = np.sort(ds.t[te])
        assert np.all(np.diff(times) == 100.0)  # one contiguous block


def test_krr_falls_back_to_the_training_mean_on_absolute_targets():
    """Away from the training data KRR must shrink to the target mean, not to 0.

    Regression test: on absolute blood-pressure targets (~130 mmHg, few training pairs) the
    uncentered kernel ridge predicted far too low for recordings unlike the training set.
    """
    pytest.importorskip("sklearn")
    from ppgwb.models.baselines import feature_models

    rng = np.random.default_rng(0)
    X = rng.normal(size=(12, 5))
    y = 130.0 + rng.normal(scale=3.0, size=12)
    X_far = X[:3] + 8.0  # unlike every training row
    models = feature_models(gate_index=0)
    for name in ("krr(rbf)", "avg(krr+rf)", "moe(sqi)"):
        pred = np.ravel(models[name].fit(X, y).predict(X_far))
        assert np.all(np.abs(pred - y.mean()) < 10), (name, pred)
