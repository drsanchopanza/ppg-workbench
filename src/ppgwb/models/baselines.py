"""Baseline and reference models. Each is a scikit-learn compatible estimator."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class ConstantRegressor:
    """Predicts a constant: the training mean, or a fixed value."""

    def __init__(self, value: float | None = None):
        self.value = value

    def get_params(self, deep: bool = False):
        return {"value": self.value}

    def set_params(self, **p):
        self.__dict__.update(p)
        return self

    def fit(self, X, y):
        self.c_ = float(np.mean(y)) if self.value is None else self.value
        return self

    def predict(self, X):
        return np.full(len(X), self.c_)


class TopKRidge:
    """Select the k features with the highest |Spearman| to the target in each fold, then Ridge.

    Selection happens inside ``fit`` (on the training fold only), so it does not leak across a
    time-aware cross-validation.
    """

    def __init__(self, k: int = 3, alpha: float = 1.0):
        self.k, self.alpha = k, alpha

    def get_params(self, deep: bool = False):
        return {"k": self.k, "alpha": self.alpha}

    def set_params(self, **p):
        self.__dict__.update(p)
        return self

    def fit(self, X, y):
        self.imp_ = SimpleImputer(strategy="median").fit(X)
        Xi = self.imp_.transform(X)
        rho = np.array(
            [
                abs(spearmanr(Xi[:, j], y)[0]) if np.std(Xi[:, j]) > 0 else 0.0
                for j in range(Xi.shape[1])
            ]
        )
        self.idx_ = np.argsort(np.nan_to_num(rho))[::-1][: self.k]
        self.m_ = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha)).fit(Xi[:, self.idx_], y)
        return self

    def predict(self, X):
        return self.m_.predict(self.imp_.transform(X)[:, self.idx_])


def _inner_cv() -> KFold:
    """Inner CV for hyperparameter search: contiguous, *unshuffled* folds.

    Rows arrive in time order, so unshuffled folds keep the inner selection time-aware, matching
    the time-blocked outer validation. Shuffled folds would let temporally adjacent (correlated)
    recordings sit on both sides of a split and favour too little regularization.
    """
    return KFold(5, shuffle=False)


def _krr():
    """RBF kernel ridge on a centered target.

    Kernel ridge has no intercept: away from the training data its prediction shrinks to 0.
    Centering the target makes it shrink to the training mean instead, which matters for
    absolute targets (e.g. cuff mmHg) and is near-neutral for residual targets around 0.
    """
    return GridSearchCV(
        TransformedTargetRegressor(
            regressor=make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler(), KernelRidge(kernel="rbf")
            ),
            transformer=StandardScaler(with_std=False),
        ),
        {
            "regressor__kernelridge__alpha": [0.03, 0.1, 0.3, 1, 3],
            "regressor__kernelridge__gamma": [0.001, 0.003, 0.01, 0.03],
        },
        cv=_inner_cv(),
        scoring="neg_mean_absolute_error",
    )


def _rf():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(n_estimators=300, max_depth=3, min_samples_leaf=3, random_state=0),
    )


def _mlp():
    """Small, strongly-regularized MLP with its size/alpha chosen by inner CV.

    ``lbfgs`` rather than the default ``adam``: on a few hundred samples adam often stops before
    converging, while lbfgs converges reliably and faster. The alpha grid reaches well past 10
    because the optimum on our data lies around 30-100. Treat it as an experiment, not a default.
    """
    return GridSearchCV(
        make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            MLPRegressor(solver="lbfgs", max_iter=3000, random_state=0),
        ),
        {
            "mlpregressor__hidden_layer_sizes": [(4,), (8,), (16,)],
            "mlpregressor__alpha": [10.0, 30.0, 100.0, 300.0],
        },
        cv=_inner_cv(),
        scoring="neg_mean_absolute_error",
    )


def feature_models(
    hr_index: int | None = None, gate_index: int | None = None, include_mlp: bool = False
) -> dict:
    """Default models operating on the feature matrix.

    With ``gate_index`` (the column of the quality gate feature) the quality-gated
    mixture-of-experts ``moe(sqi)`` is included; the equal-weight ``avg(krr+rf)`` is always
    included. ``include_mlp`` adds an ``mlp`` experiment - off by default because its inner-CV
    grid search is far slower than the other models and it tends to overfit on little data.
    """
    from ppgwb.models.ensemble import AveragedRegressor, QualityGatedMoE

    models: dict = {
        "mean": ConstantRegressor(),
        "ridge(all)": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0)
        ),
        "topk-ridge": TopKRidge(k=3, alpha=1.0),
        "random-forest": _rf(),
        "krr(rbf)": _krr(),
    }
    if include_mlp:
        models["mlp"] = _mlp()
    if hr_index is not None:
        models["linear(hr)"] = make_pipeline(
            SimpleImputer(strategy="median"), _ColumnSelector([hr_index]), LinearRegression()
        )
    models["avg(krr+rf)"] = AveragedRegressor([("krr", _krr()), ("rf", _rf())])
    if gate_index is not None:
        models["moe(sqi)"] = QualityGatedMoE(gate_index, high=_krr(), low=_rf())
    return models


class _ColumnSelector:
    """Pick fixed columns; keeps the pipeline simple for single-feature models."""

    def __init__(self, cols):
        self.cols = cols

    def get_params(self, deep: bool = False):
        return {"cols": self.cols}

    def set_params(self, **p):
        self.__dict__.update(p)
        return self

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.cols]
