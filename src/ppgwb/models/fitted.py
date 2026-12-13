"""A saved set of trained models: train once, apply to new recordings without retraining.

The set holds, per target (``sys``, ``dia``), fitted estimators that predict the residual over
a personal offset, the feature order they expect, each model's typical error (cross-validated
when the set was trained), and an offset schedule: a list of ``(from_unix, {target: value})``
entries; the entry in force at a recording's start time is added back to the residual.

Files are Python pickles: load only model files you created yourself.
"""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "ppgwb.fitted-models/1"


@dataclass
class FittedModelSet:
    feature_names: list[str]
    models: dict[str, dict[str, Any]]  # target -> name -> fitted estimator
    typical_error: dict[str, dict[str, float]]  # target -> name -> MAE (or NaN)
    offsets: list[tuple[float, dict[str, float]]]  # (from_unix, {target: offset}), sorted
    label: str = "trained models"
    meta: dict[str, Any] = field(default_factory=dict)

    def offset_at(self, t_unix: float, target: str) -> float | None:
        """Offset in force at ``t_unix``: the latest entry at or before it, else the first."""
        if not self.offsets:
            return None
        valid = [o for t, o in self.offsets if t <= t_unix and target in o]
        if valid:
            return valid[-1][target]
        first = [o for _, o in self.offsets if target in o]
        return first[0][target] if first else None

    def predict(self, features: dict[str, float], t_unix: float) -> dict[str, dict[str, float]]:
        """``{target: {model: value}}``: residual prediction plus the offset in force.

        If no offset is known, the residual (deviation from the personal baseline) is returned
        and ``meta['residual_only']`` should be shown to the reader.
        """
        x = np.array([[features.get(k, np.nan) for k in self.feature_names]], dtype=float)
        out: dict[str, dict[str, float]] = {}
        for target, models in self.models.items():
            off = self.offset_at(t_unix, target)
            out[target] = {
                name: float(np.ravel(m.predict(x))[0]) + (off or 0.0) for name, m in models.items()
            }
        return out

    def save(self, path: str | Path) -> Path:
        path = Path(path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {**self.meta, "format": FORMAT, "saved_at": time.time()}
        with open(path, "wb") as f:
            pickle.dump({**self.__dict__, "meta": meta}, f)
        return path

    @classmethod
    def load(cls, path: str | Path) -> FittedModelSet:
        with open(Path(path).expanduser(), "rb") as f:
            d = pickle.load(f)
        if d.get("meta", {}).get("format") != FORMAT:
            raise ValueError(f"{path}: not a ppgwb model set ({FORMAT})")
        return cls(**d)


def fit_model_set(
    datasets: dict[str, Any],
    offsets: list[tuple[float, dict[str, float]]],
    label: str,
    n_blocks: int = 5,
    include_prior: bool = False,
    **meta: Any,
) -> FittedModelSet:
    """Fit every default feature model on each target's dataset (residual targets).

    ``datasets``: ``{target: FeatureDataset}`` whose ``y`` is already the residual. The typical
    error stored per model is its time-blocked cross-validation MAE on that dataset.
    """
    from sklearn.base import clone

    from ppgwb.models.baselines import feature_models
    from ppgwb.models.validation import blocked_cv_predict, evaluate

    names: list[str] | None = None
    models: dict[str, dict[str, Any]] = {}
    errors: dict[str, dict[str, float]] = {}
    n_train: dict[str, int] = {}
    for target, ds in datasets.items():
        if names is None:
            names = list(ds.feature_names)
        elif list(ds.feature_names) != names:
            raise ValueError("all datasets must share the feature order")
        hr = names.index("hr_mean") if "hr_mean" in names else None
        gate = names.index("quality") if "quality" in names else None
        models[target], errors[target] = {}, {}
        for name, model in feature_models(hr, gate).items():
            cv = blocked_cv_predict(model, ds.X, ds.y, ds.t, n_blocks)
            errors[target][name] = evaluate(cv, ds.y)["mae"]
            models[target][name] = clone(model).fit(ds.X, ds.y)
        n_train[target] = len(ds)
    if include_prior:
        add_shipped_prior(models, errors, names or [])
    return FittedModelSet(
        names or [],
        models,
        errors,
        sorted(offsets, key=lambda o: o[0]),
        label,
        {"n_train": n_train, **meta},
    )


def add_shipped_prior(models: dict, errors: dict, feature_names: list[str]) -> None:
    """Add the shipped base prior (B) as model 'prior (B)' where one ships for the target."""
    from ppgwb.models.portable import RidgeBaseModel, default_base_path

    for target in ("sys", "dia"):
        try:
            base = RidgeBaseModel.load(default_base_path(target))
        except (FileNotFoundError, OSError):
            continue
        if feature_names and list(base.feature_names) != list(feature_names):
            continue
        models.setdefault(target, {})["prior (B)"] = base
        errors.setdefault(target, {})["prior (B)"] = float("nan")


def prior_model_set(offsets: list[tuple[float, dict[str, float]]] | None = None) -> FittedModelSet:
    """A model set made of the shipped prior only - usable without any own training data."""
    from ppgwb.features import FEATURE_KEYS

    models: dict = {}
    errors: dict = {}
    add_shipped_prior(models, errors, list(FEATURE_KEYS))
    if not models:
        raise ValueError("no base prior ships with this build")
    return FittedModelSet(
        list(FEATURE_KEYS), models, errors, offsets or [], "shipped base prior (B)"
    )
