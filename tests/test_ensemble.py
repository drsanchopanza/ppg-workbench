import numpy as np
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

from ppgwb.models.ensemble import AveragedRegressor, QualityGatedMoE


def _imputing_lr():
    return make_pipeline(SimpleImputer(strategy="median"), LinearRegression())


def _data():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((60, 4))
    y = X[:, 0] * 3 + X[:, 1] + 0.1 * rng.standard_normal(60)
    return X, y


def test_averaged_regressor_is_mean_of_bases():
    X, y = _data()
    a = LinearRegression().fit(X, y)
    b = LinearRegression().fit(X, y)
    avg = AveragedRegressor([("a", LinearRegression()), ("b", LinearRegression())]).fit(X, y)
    expected = (a.predict(X) + b.predict(X)) / 2
    assert np.allclose(avg.predict(X), expected)


def test_averaged_regressor_cloneable():
    X, y = _data()
    avg = clone(AveragedRegressor([("a", LinearRegression())])).fit(X, y)
    assert avg.predict(X).shape == (60,)


def test_moe_routes_by_gate_threshold():
    X, y = _data()
    gate = 3  # column 3 is the gate feature
    X[:, gate] = np.arange(60)  # strictly increasing -> median split is clean
    moe = QualityGatedMoE(gate, high=LinearRegression(), low=LinearRegression()).fit(X, y)
    assert moe.threshold_ == float(np.median(X[:, gate]))
    assert abs(moe.high_share(X) - 0.5) < 0.02


def test_moe_missing_gate_goes_to_low():
    X, y = _data()
    gate = 3
    X[:, gate] = 10.0
    moe = QualityGatedMoE(gate, high=_imputing_lr(), low=_imputing_lr()).fit(X, y)
    Xq = X[:1].copy()
    Xq[0, gate] = np.nan  # missing gate value
    # prediction must equal the low (robust) expert's prediction, not crash
    assert np.isfinite(moe.predict(Xq)[0])
    assert np.isclose(moe.predict(Xq)[0], moe.low_.predict(Xq)[0])
