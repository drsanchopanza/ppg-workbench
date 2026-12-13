"""Portable linear base model and fine-tuning (optional pretrained prior).

A :class:`RidgeBaseModel` is a plain linear model over the fixed feature vector that predicts the
**residual over a personal baseline** (a blood-pressure *deviation*, not an absolute value). It
carries its own imputation and standardization so it is self-contained and reproducible, and it
serializes to a small JSON artifact.

Two ways to use it (see docs/models.md):

* **A - from scratch:** ignore the base and train a model on your own reference values.
* **B - fine-tune a prior:** start from a base model and let your own cuff data adjust it. Fine-
  tuning is a ridge penalty toward the base weights (``||y - Xw||^2 + alpha*||w - w_base||^2``),
  so one parameter trades off trusting the base against adapting to your data.

A base model encodes only how pulse shape maps to a deviation; it holds no absolute values. The
personal offset that turns a deviation into mmHg always comes from the user's own calibration.
This is an experimental prior, not a validated or universal model.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ppgwb.features import FEATURE_KEYS

FORMAT = "ppgwb.ridge-base/1"


def default_base_path(target: str) -> Path:
    """Path to the optional pretrained base artifact shipped with the package, if present."""
    from importlib.resources import files

    return Path(str(files("ppgwb.models").joinpath("base", f"ridge_{target}.json")))


@dataclass
class RidgeBaseModel:
    """A self-contained linear residual predictor over :data:`ppgwb.features.FEATURE_KEYS`."""

    target: str  # "sys" or "dia"
    feature_names: list[str]
    impute: np.ndarray  # per-feature fill value for NaN (median at training)
    center: np.ndarray  # per-feature mean (standardization)
    scale: np.ndarray  # per-feature std (standardization; zeros -> 1)
    coef: np.ndarray  # weights in standardized feature space
    intercept: float
    alpha: float  # ridge strength used to fit this model
    fs: float = 100.0
    meta: dict | None = None

    def _design(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        filled = np.where(np.isnan(X), self.impute, X)
        return (filled - self.center) / self.scale

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the residual (deviation over the personal baseline) for each row."""
        return self._design(X) @ self.coef + self.intercept

    # --- persistence -------------------------------------------------------
    def to_json(self) -> str:
        d = asdict(self)
        for k in ("impute", "center", "scale", "coef"):
            d[k] = np.asarray(d[k], dtype=float).tolist()
        d["format"] = FORMAT
        return json.dumps(d, indent=2)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json())

    @classmethod
    def load(cls, path: str | Path) -> RidgeBaseModel:
        d = json.loads(Path(path).read_text())
        if d.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} artifact: {path}")
        return cls(
            target=d["target"],
            feature_names=list(d["feature_names"]),
            impute=np.array(d["impute"], float),
            center=np.array(d["center"], float),
            scale=np.array(d["scale"], float),
            coef=np.array(d["coef"], float),
            intercept=float(d["intercept"]),
            alpha=float(d["alpha"]),
            fs=float(d.get("fs", 100.0)),
            meta=d.get("meta"),
        )

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        target: str,
        *,
        alpha: float = 10.0,
        feature_names: list[str] | None = None,
        fs: float = 100.0,
        meta: dict | None = None,
    ) -> RidgeBaseModel:
        """Fit a base model on (features, residual target)."""
        from sklearn.linear_model import Ridge

        names = list(feature_names or FEATURE_KEYS)
        X = np.asarray(X, dtype=float)
        impute = np.nanmedian(X, axis=0)
        impute = np.where(np.isnan(impute), 0.0, impute)
        filled = np.where(np.isnan(X), impute, X)
        center = filled.mean(axis=0)
        scale = filled.std(axis=0)
        scale = np.where(scale > 0, scale, 1.0)
        Xs = (filled - center) / scale
        r = Ridge(alpha=alpha).fit(Xs, y)
        return cls(
            target=target,
            feature_names=names,
            impute=impute,
            center=center,
            scale=scale,
            coef=r.coef_.astype(float),
            intercept=float(r.intercept_),
            alpha=alpha,
            fs=fs,
            meta=meta,
        )


class FineTuneRidge:
    """Fine-tune a :class:`RidgeBaseModel` on new data with a ridge penalty toward the base.

    Minimizes ``||y - Xw||^2 + alpha*||w - w_base||^2`` in the base's standardized feature space.
    Large ``alpha`` keeps the base; small ``alpha`` adapts freely. scikit-learn compatible and
    cloneable, so it drops into time-aware cross-validation.
    """

    def __init__(self, base: RidgeBaseModel, alpha: float = 10.0):
        self.base = base
        self.alpha = alpha

    def get_params(self, deep: bool = False):
        return {"base": self.base, "alpha": self.alpha}

    def set_params(self, **p):
        self.__dict__.update(p)
        return self

    def fit(self, X, y):
        from sklearn.linear_model import Ridge

        Xs = self.base._design(X)
        resid = np.asarray(y, dtype=float) - (Xs @ self.base.coef + self.base.intercept)
        u = Ridge(alpha=self.alpha).fit(Xs, resid)  # adjustment on top of the base
        self.coef_ = self.base.coef + u.coef_
        self.intercept_ = self.base.intercept + float(u.intercept_)
        return self

    def predict(self, X):
        return self.base._design(X) @ self.coef_ + self.intercept_

    def as_base(self) -> RidgeBaseModel:
        """Freeze the fine-tuned weights into a new standalone base model."""
        meta = dict(self.base.meta or {})
        meta["finetuned_alpha"] = self.alpha
        return RidgeBaseModel(
            self.base.target,
            list(self.base.feature_names),
            self.base.impute,
            self.base.center,
            self.base.scale,
            self.coef_,
            self.intercept_,
            self.alpha,
            self.base.fs,
            meta,
        )
