"""Assess model prediction quality against real measured blood pressure.

This judges how close a model's PPG-based prediction comes to an independently measured cuff
value. It is NOT calibration and NOT training: the cuff readings you mark as the assessment set
are ground truth only -- they are never used to train a model or to set a personal offset. A
recording that pairs with an assessment reading is excluded from the training set as well, so the
number is an honest held-out comparison and not the model judging data it has already seen.

The model predicts an absolute blood-pressure value from the PPG (no offset applied), which is
compared against the absolute cuff value. Statistics follow the usual method-comparison set
(bias, limits of agreement, MAE, correlation, and the share of predictions within 5/10/15 mmHg).

This is a method comparison on your own data against one cuff, not a clinical validation, and the
within-threshold shares are descriptive numbers, not a medical accuracy standard.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ppgwb.devices.base import RawRecording, ReferenceValue
from ppgwb.labeling.pair import pair_by_time
from ppgwb.models.baselines import feature_models
from ppgwb.models.dataset import FeatureDataset


@dataclass
class Agreement:
    """Agreement of one model's predictions with the measured cuff value, on the assessment set."""

    model: str
    n: int
    bias: float  # mean(prediction - measured); + = model reads high
    sd: float  # sd of the error (prediction - measured)
    mae: float
    loa_low: float  # bias - 1.96 sd  (Bland-Altman lower limit of agreement)
    loa_high: float  # bias + 1.96 sd
    r: float  # Pearson r between prediction and measured value
    within5: float  # % of predictions within 5 mmHg of measured
    within10: float
    within15: float


@dataclass
class Assessment:
    target: str
    n_train: int
    n_assess: int
    measured_mean: float
    measured_sd: float
    rows: list[Agreement]
    notes: list[str]


def _agreement(name: str, pred: np.ndarray, measured: np.ndarray) -> Agreement:
    err = pred - measured
    n = len(err)
    sd = float(np.std(err, ddof=1)) if n > 1 else float("nan")
    r = (
        float(np.corrcoef(pred, measured)[0, 1])
        if n > 2 and np.std(pred) > 1e-9 and np.std(measured) > 1e-9
        else float("nan")
    )
    within = lambda t: float(np.mean(np.abs(err) <= t) * 100.0)  # noqa: E731
    bias = float(np.mean(err))
    return Agreement(
        name,
        n,
        bias,
        sd,
        float(np.mean(np.abs(err))),
        bias - 1.96 * sd,
        bias + 1.96 * sd,
        r,
        within(5),
        within(10),
        within(15),
    )


def assess(
    records: list[RawRecording],
    references: list[ReferenceValue],
    target: str = "sys",
    *,
    assess_tag: str,
    tol_s: float = 120.0,
    base=None,
    finetune_alpha: float = 10.0,
) -> Assessment:
    """Judge PPG-based predictions against cuff readings tagged ``assess_tag`` (ground truth).

    References carrying ``meta['tag'] == assess_tag`` are the assessment set; all other cuff
    readings train the models. Failed cuff readings (``meta['ok'] is False``) are dropped from
    both. Returns an :class:`Assessment` with one :class:`Agreement` row per model.

    With ``base`` (a :class:`~ppgwb.models.portable.RidgeBaseModel`), two extra rows compare the
    pretrained prior (B) against the cuff: ``base(prior)`` uses the prior untouched, and
    ``base(ft a=..)`` fine-tunes it on the training readings. Both predict a residual, so the
    personal cuff baseline (median of the training readings) is added back to get mmHg.
    """
    ok = [r for r in references if r.meta.get("ok", True)]
    assess_refs = [r for r in ok if r.meta.get("tag") == assess_tag]
    train_refs = [r for r in ok if r.meta.get("tag") != assess_tag]
    notes: list[str] = []
    if not assess_refs:
        raise ValueError(
            f"no cuff readings tagged {assess_tag!r} to assess against "
            f"(record some with:  ppgwb session --tag {assess_tag})"
        )
    if not train_refs:
        raise ValueError(
            "no untagged cuff readings left to train on (all readings carry the assessment tag)"
        )

    test_pairs = pair_by_time(records, assess_refs, tol_s=tol_s)
    if not test_pairs:
        raise ValueError(f"no band recording within {tol_s:.0f}s of any assessment reading")
    used = {id(p.record) for p in test_pairs}
    train_records = [rec for rec in records if id(rec) not in used]
    train_pairs = pair_by_time(train_records, train_refs, tol_s=tol_s)
    if not train_pairs:
        raise ValueError("no band recording pairs with a training cuff reading")

    ds_tr = FeatureDataset.from_pairs(train_pairs, target=target)
    ds_te = FeatureDataset.from_pairs(test_pairs, target=target)  # same FEATURE_KEYS order

    hr_index = ds_tr.feature_names.index("hr_mean") if "hr_mean" in ds_tr.feature_names else None
    gate_index = ds_tr.feature_names.index("quality") if "quality" in ds_tr.feature_names else None

    from sklearn.base import clone

    rows: list[Agreement] = []
    for name, model in feature_models(hr_index, gate_index).items():
        pred = np.ravel(clone(model).fit(ds_tr.X, ds_tr.y).predict(ds_te.X))
        rows.append(_agreement(name, pred, ds_te.y))

    if base is not None:
        from ppgwb.labeling import personal_offset
        from ppgwb.models.portable import FineTuneRidge

        if list(base.feature_names) != list(ds_te.feature_names):
            raise ValueError("base feature set does not match this build's features")
        off = personal_offset(train_refs).get(target)  # cuff baseline (median of training reads)
        if off is None:
            raise ValueError(f"cannot form a personal baseline for '{target}' from training reads")
        # the base predicts a residual over the baseline -> add the baseline back for absolute mmHg
        rows.append(_agreement("base(prior)", base.predict(ds_te.X) + off, ds_te.y))
        ft = FineTuneRidge(base, finetune_alpha).fit(ds_tr.X, ds_tr.y - off)
        rows.append(
            _agreement(f"base(ft a={finetune_alpha:g})", ft.predict(ds_te.X) + off, ds_te.y)
        )

    rows.sort(key=lambda a: a.mae)

    if len(test_pairs) < 10:
        notes.append(
            f"only {len(test_pairs)} assessment pairs: the numbers are very noisy "
            f"-- collect more cuff readings tagged {assess_tag!r}"
        )
    if ds_te.y.std() < 3.0:
        notes.append(
            f"measured {target} spans only ~{ds_te.y.std():.1f} mmHg across the "
            "assessment set: correlation and the model ranking are unreliable -- "
            "assess across a real range of blood pressure"
        )
    return Assessment(
        target,
        len(train_pairs),
        len(test_pairs),
        float(ds_te.y.mean()),
        float(ds_te.y.std()),
        rows,
        notes,
    )
