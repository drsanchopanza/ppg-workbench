"""Model interpretation: grouped permutation importance and partial dependence.

Grouped because many pulse-wave features are strongly correlated (the widths with each other,
etc.), so permuting them one at a time understates their joint importance.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import clone

from ppgwb.models.validation import blocked_time_splits

# Feature groups by name (see ppgwb.features). Unlisted features fall into "other".
FEATURE_GROUPS: dict[str, list[str]] = {
    "rate & variability": [
        "n_beats",
        "ibi_frac_ok",
        "ibi_mean_s",
        "hr_mean",
        "sdnn_ms",
        "rmssd_ms",
        "hr_cv",
    ],
    "level & amplitude": ["amp_filt", "signal_mean", "signal_std"],
    "upstroke": ["t_rise_s", "rise_frac", "slope_max_n", "area_sys_frac"],
    "widths": ["w25_s", "w50_s", "w75_s", "t_decay50_s", "t_dia_s"],
    "split widths": [
        f"{p}{lvl}{s}"
        for lvl in ("10", "25", "33", "50", "66", "75")
        for p, s in (("st", "_s"), ("dt", "_s"), ("dtst", ""))
    ],
    "shape stats & apg": ["skew", "kurt", "apg_ba", "apg_ea"],
    "quality": ["quality"],
}


def group_columns(feature_names: list[str]) -> dict[str, list[int]]:
    idx = {k: i for i, k in enumerate(feature_names)}
    groups = {g: [idx[k] for k in ks if k in idx] for g, ks in FEATURE_GROUPS.items()}
    groups = {g: cols for g, cols in groups.items() if cols}
    covered = {c for cols in groups.values() for c in cols}
    rest = [i for i in range(len(feature_names)) if i not in covered]
    if rest:
        groups["other"] = rest
    return groups


def permutation_importance(
    model,
    X: np.ndarray,
    y: np.ndarray,
    cols_list: list[list[int]],
    times: np.ndarray,
    n_blocks: int = 5,
    repeats: int = 20,
    rng: np.random.Generator | None = None,
) -> tuple[float, np.ndarray]:
    """Increase in blocked-CV MAE when each column group is permuted in the test fold.

    Values are drawn from the training distribution. Returns (base MAE, importances per group).
    """
    rng = rng or np.random.default_rng(0)
    base: list[float] = []
    inc: dict[int, list[float]] = {i: [] for i in range(len(cols_list))}
    for tr, te in blocked_time_splits(times, n_blocks):
        m = clone(model).fit(X[tr], y[tr])
        e0 = np.mean(np.abs(m.predict(X[te]) - y[te]))
        base.append(e0)
        for i, cols in enumerate(cols_list):
            deltas = []
            for _ in range(repeats):
                Xp = X[te].copy()
                Xp[:, cols] = X[rng.choice(tr, len(te))][:, cols]
                deltas.append(np.mean(np.abs(m.predict(Xp) - y[te])) - e0)
            inc[i].append(np.mean(deltas))
    return float(np.mean(base)), np.array([np.mean(inc[i]) for i in range(len(cols_list))])


def partial_dependence(model, X: np.ndarray, j: int, grid: np.ndarray) -> np.ndarray:
    """Mean prediction as feature ``j`` is swept over ``grid``, others held at their values."""
    out = []
    for g in grid:
        Xg = X.copy()
        Xg[:, j] = g
        out.append(model.predict(Xg).mean())
    return np.array(out)
