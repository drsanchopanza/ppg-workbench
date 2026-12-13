"""Ensemble models that combine the base feature models.

Both are scikit-learn compatible (``fit``/``predict``, cloneable), so they drop into the same
time-aware cross-validation and the assessment tool as any other model.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import clone


class AveragedRegressor:
    """Equal-weight mean of several base estimators' predictions.

    Helps when the base models make partly uncorrelated errors (e.g. a smooth kernel model and a
    local tree model); the average is never worse than the worst and often beats both.
    """

    def __init__(self, estimators):
        self.estimators = estimators  # list of (name, estimator)

    def get_params(self, deep: bool = False):
        return {"estimators": self.estimators}

    def set_params(self, **p):
        self.__dict__.update(p)
        return self

    def fit(self, X, y):
        self.fitted_ = [(n, clone(e).fit(X, y)) for n, e in self.estimators]
        return self

    def predict(self, X):
        return np.mean([e.predict(X) for _, e in self.fitted_], axis=0)


class QualityGatedMoE:
    """Route each sample to one of two experts by a gate feature (train-median threshold).

    Samples whose gate value is at or above the threshold (higher quality) go to ``high`` (the
    sharper, more sensitive expert); the rest, and samples with a missing gate value, go to
    ``low`` (the more robust expert). The threshold is the median of the gate feature on the
    training fold only, so it does not leak across a time-aware split.
    """

    def __init__(self, gate_index: int, high, low):
        self.gate_index = gate_index
        self.high = high
        self.low = low

    def get_params(self, deep: bool = False):
        return {"gate_index": self.gate_index, "high": self.high, "low": self.low}

    def set_params(self, **p):
        self.__dict__.update(p)
        return self

    def fit(self, X, y):
        g = np.asarray(X, dtype=float)[:, self.gate_index]
        self.threshold_ = float(np.nanmedian(g)) if np.isfinite(g).any() else 0.0
        self.high_ = clone(self.high).fit(X, y)
        self.low_ = clone(self.low).fit(X, y)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        g = X[:, self.gate_index]
        to_high = np.isfinite(g) & (g >= self.threshold_)
        out = np.asarray(self.low_.predict(X), dtype=float)  # robust expert is the default
        if to_high.any():
            out[to_high] = self.high_.predict(X[to_high])
        return out

    def high_share(self, X) -> float:
        """Fraction of samples routed to the high-quality expert (diagnostic)."""
        g = np.asarray(X, dtype=float)[:, self.gate_index]
        return float(np.mean(np.isfinite(g) & (g >= self.threshold_)))
