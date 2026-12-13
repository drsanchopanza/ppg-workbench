"""Time-aware validation.

Neighbouring recordings are strongly correlated, so random K-fold leaks information and
overstates performance. Use contiguous time blocks instead.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np


def blocked_time_splits(
    times: np.ndarray, n_blocks: int = 5
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, test_idx), each test set being one contiguous block in time."""
    order = np.argsort(np.asarray(times))
    for block in np.array_split(order, n_blocks):
        if len(block) == 0:
            continue
        test = np.sort(block)
        train = np.setdiff1d(order, block)
        yield train, test


def cv_predict(model, X: np.ndarray, y: np.ndarray, splitter) -> np.ndarray:
    """Out-of-fold predictions for every sample using a scikit-learn style splitter."""
    from sklearn.base import clone

    pred = np.full(len(y), np.nan)
    for tr, te in splitter.split(X):
        pred[te] = np.ravel(clone(model).fit(X[tr], y[tr]).predict(X[te]))
    return pred


def evaluate(pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """MAE, Pearson r and variance ratio (var(pred)/var(y); near 0 = flat prediction)."""
    from scipy.stats import pearsonr

    mae = float(np.mean(np.abs(pred - y)))
    r = float(pearsonr(pred, y)[0]) if np.std(pred) > 1e-9 and len(y) > 2 else float("nan")
    vr = float(np.var(pred) / np.var(y)) if np.var(y) > 0 else float("nan")
    return {"mae": mae, "r": r, "var_ratio": vr}


def blocked_cv_predict(
    model, X: np.ndarray, y: np.ndarray, times: np.ndarray, n_blocks: int = 5
) -> np.ndarray:
    """Out-of-fold predictions using contiguous time blocks as test sets."""
    from sklearn.base import clone

    pred = np.full(len(y), np.nan)
    for tr, te in blocked_time_splits(times, n_blocks):
        pred[te] = np.ravel(clone(model).fit(X[tr], y[tr]).predict(X[te]))
    return pred
