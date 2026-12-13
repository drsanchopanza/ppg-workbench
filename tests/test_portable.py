import numpy as np
from sklearn.base import clone

from ppgwb.models.portable import FineTuneRidge, RidgeBaseModel, default_base_path


def _linear(n=200, d=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    w = np.array([2.0, -1.0, 0.5, 0.0, 0.0, 0.0])
    y = X @ w + 0.1 * rng.standard_normal(n)
    names = [f"f{i}" for i in range(d)]
    return X, y, names


def test_fit_and_predict_recovers_linear_signal():
    X, y, names = _linear()
    base = RidgeBaseModel.fit(X, y, target="sys", alpha=1.0, feature_names=names)
    pred = base.predict(X)
    assert np.corrcoef(pred, y)[0, 1] > 0.95


def test_json_round_trip_preserves_predictions(tmp_path):
    X, y, names = _linear()
    base = RidgeBaseModel.fit(X, y, target="dia", alpha=3.0, feature_names=names)
    p = tmp_path / "base.json"
    base.save(p)
    loaded = RidgeBaseModel.load(p)
    assert loaded.target == "dia" and loaded.feature_names == names
    assert np.allclose(loaded.predict(X), base.predict(X))


def test_nan_features_are_imputed():
    X, y, names = _linear()
    base = RidgeBaseModel.fit(X, y, target="sys", alpha=1.0, feature_names=names)
    Xq = X[:1].copy()
    Xq[0, 0] = np.nan
    assert np.isfinite(base.predict(Xq)[0])  # imputed, does not crash


def test_finetune_high_alpha_stays_near_base():
    X, y, names = _linear()
    base = RidgeBaseModel.fit(X, y, target="sys", alpha=1.0, feature_names=names)
    ft = FineTuneRidge(base, alpha=1e6).fit(X, y)  # huge pull toward the base
    assert np.allclose(ft.predict(X), base.predict(X), atol=1e-2)


def test_finetune_recenters_a_shifted_target():
    # new data equal to the base prediction plus a constant shift: fine-tuning should absorb it
    X, y, names = _linear()
    base = RidgeBaseModel.fit(X, y, target="sys", alpha=1.0, feature_names=names)
    shifted = base.predict(X) + 7.0
    ft = FineTuneRidge(base, alpha=10.0).fit(X, shifted)
    assert abs(np.mean(ft.predict(X) - shifted)) < abs(np.mean(base.predict(X) - shifted))
    assert np.mean(np.abs(ft.predict(X) - shifted)) < 2.0


def test_finetune_cloneable_for_cv():
    X, y, names = _linear()
    base = RidgeBaseModel.fit(X, y, target="sys", alpha=1.0, feature_names=names)
    ft = clone(FineTuneRidge(base, alpha=5.0)).fit(X, y)
    assert ft.predict(X).shape == (len(y),)


def test_shipped_default_base_loads_if_present():
    for target in ("sys", "dia"):
        p = default_base_path(target)
        if p.exists():  # the repo ships one; wheels may not
            base = RidgeBaseModel.load(p)
            assert base.target == target
            assert len(base.coef) == len(base.feature_names)
