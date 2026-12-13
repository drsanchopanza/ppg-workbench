"""Section 'models': what each model predicts for the selected recording(s), next to its error.

For every selected recording and target (sys, dia), each model is trained on all OTHER
recordings and predicts this one. The prediction is never shown alone: next to it stand the
model's error in time-blocked cross-validation on the training data and, if one exists, the
reference value paired with this recording. Models work in residual space (value minus a
personal offset), like the rest of the workbench; the offset is added back for display.

Where training targets, offsets and references come from is pluggable: a
:class:`ModelSource`. The default, :class:`CuffSource`, uses the reference device's stored
readings (the cuff). Pass another source via ``build_report(model_source=...)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

if TYPE_CHECKING:
    from ppgwb.report.base import ReportContext

TARGETS = ("sys", "dia")
MIN_TRAIN_PAIRS = 10  # below this, only the shipped prior is shown (it needs no training)
MODEL_COLOR = "#1f4e79"
PRIOR_COLOR = "#7d3c98"
REF_COLOR = "#c0392b"


@dataclass
class TrainingSet:
    """Training data for one target in residual space, plus what is known about the subject."""

    X: np.ndarray
    y_resid: np.ndarray
    t: np.ndarray
    feature_names: list[str]
    offset: float  # personal offset added back to every prediction
    reference: float | None  # reference value paired with the subject, if any
    reference_label: str = "reference"
    notes: list[str] = field(default_factory=list)


class ModelSource(Protocol):
    label: str

    def training_set(self, subject, target: str) -> TrainingSet:
        """Training data that excludes ``subject`` (a RawRecording), for ``target``."""
        ...


class CuffSource:
    """Cuff readings from the store as reference.

    Offset: median of all OK cuff readings that are not paired with the subject. With
    ``calib_window=(start_unix, end_unix)`` the offset comes only from the readings inside that
    resting window, and those readings are not used for training (as in ``ppgwb train --calib``).
    """

    label = "cuff readings (reference device)"

    def __init__(
        self,
        store,
        ppg_device: str = "hilo_band",
        reference_device: str = "hilo_cuff",
        exclude_tags: tuple[str, ...] = (),
        tol_s: float = 120.0,
        calib_window: tuple[float, float] | None = None,
    ) -> None:
        from ppgwb.devices.base import ReferenceValue

        self.records = list(store.iter(ppg_device))
        refs = [
            ReferenceValue(
                device=r["device"], t_unix=r["t_unix"], values=r["values"], meta=r.get("meta", {})
            )
            for r in store.list_references(reference_device, limit=100000)
        ]
        self.refs = [
            r for r in refs if r.meta.get("ok", True) and r.meta.get("tag") not in exclude_tags
        ]
        self.tol_s = tol_s
        self.calib_window = calib_window

    def training_set(self, subject, target: str) -> TrainingSet:
        from ppgwb.labeling import pair_by_time, personal_offset, split_calibration
        from ppgwb.models.dataset import FeatureDataset

        own = pair_by_time([subject], self.refs, tol_s=self.tol_s)
        own_ref = own[0].reference if own else None
        refs = [r for r in self.refs if r is not own_ref]
        notes = []
        if self.calib_window is not None:
            cal, refs = split_calibration(refs, window=self.calib_window)
            notes.append(
                f"offset from {len(cal)} cuff reading(s) in the resting window; "
                "those are not used for training"
            )
        else:
            cal = refs
            notes.append("offset: median of all cuff readings (see --calib-window)")
        off = personal_offset(cal).get(target)
        if off is None:
            raise ValueError(f"no cuff readings with '{target}' for the offset")
        others = [r for r in self.records if r.record_id != subject.record_id]
        pairs = pair_by_time(others, refs, tol_s=self.tol_s)
        if not pairs:
            raise ValueError("no recording pairs with a cuff reading")
        ds = FeatureDataset.from_pairs(pairs, target=target)
        ref = own_ref.values.get(target) if own_ref else None
        return TrainingSet(ds.X, ds.y - off, ds.t, ds.feature_names, off, ref, "cuff", notes)


@dataclass
class ModelRow:
    name: str
    prediction: float
    cv_mae: float
    cv_r: float
    prior: bool = False
    error_kind: str = "cv"  # "cv": cross-validated; "fixed": model not trained on these pairs


def _subject_features(subject, feature_names: list[str]) -> np.ndarray:
    from ppgwb.features import features_from_record
    from ppgwb.standardize import to_record

    feats = features_from_record(to_record(subject))
    return np.array([[feats.get(k, np.nan) for k in feature_names]], dtype=float)


def _rows(
    ts: TrainingSet,
    x: np.ndarray,
    target: str,
    n_blocks: int,
    use_prior: bool,
    finetune_alpha: float = 10.0,
) -> list[ModelRow]:
    from sklearn.base import clone

    from ppgwb.models import evaluate
    from ppgwb.models.baselines import feature_models
    from ppgwb.models.validation import blocked_cv_predict

    names = ts.feature_names
    hr = names.index("hr_mean") if "hr_mean" in names else None
    gate = names.index("quality") if "quality" in names else None
    blocks = max(2, min(n_blocks, len(ts.y_resid) // 3))
    trainable = len(ts.y_resid) >= MIN_TRAIN_PAIRS
    rows = []
    if not trainable:
        ts.notes.append(
            f"only {len(ts.y_resid)} training pairs (< {MIN_TRAIN_PAIRS}): "
            "trained models skipped, prior shown as is"
        )
    for name, model in feature_models(hr, gate).items() if trainable else ():
        try:
            m = evaluate(blocked_cv_predict(model, ts.X, ts.y_resid, ts.t, blocks), ts.y_resid)
            pred = float(np.ravel(clone(model).fit(ts.X, ts.y_resid).predict(x))[0])
        except ValueError as e:
            ts.notes.append(f"{name} skipped: {str(e)[:60]}")
            continue
        rows.append(ModelRow(name, pred + ts.offset, m["mae"], m["r"]))
    if use_prior:
        from ppgwb.models.portable import RidgeBaseModel, default_base_path

        try:
            base = RidgeBaseModel.load(default_base_path(target))
        except (FileNotFoundError, OSError):
            base = None
        if base is not None and list(base.feature_names) == list(names):
            resid = base.predict(ts.X)
            err = resid - ts.y_resid
            r = (
                float(np.corrcoef(resid, ts.y_resid)[0, 1])
                if np.std(resid) > 1e-9 and np.std(ts.y_resid) > 1e-9
                else float("nan")
            )
            rows.append(
                ModelRow(
                    "prior (B)",
                    float(base.predict(x)[0]) + ts.offset,
                    float(np.mean(np.abs(err))),
                    r,
                    prior=True,
                    error_kind="fixed",
                )
            )
            if trainable:
                from ppgwb.models.portable import FineTuneRidge

                ft = FineTuneRidge(base, finetune_alpha)
                m = evaluate(blocked_cv_predict(ft, ts.X, ts.y_resid, ts.t, blocks), ts.y_resid)
                pred = float(np.ravel(clone(ft).fit(ts.X, ts.y_resid).predict(x))[0])
                rows.append(
                    ModelRow(
                        f"prior+ft a={finetune_alpha:g}",
                        pred + ts.offset,
                        m["mae"],
                        m["r"],
                        prior=True,
                    )
                )
    rows.sort(key=lambda r: (math.isnan(r.cv_mae), r.cv_mae))
    return rows


def _fmt(v: float | None, nd: int = 1) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


def _target_block(fig, top: float, target: str, ts: TrainingSet, rows: list[ModelRow]) -> None:
    if not rows:
        fig.text(0.08, top - 0.03, f"{target}: no model output", fontsize=8)
        fig.text(0.08, top - 0.05, "\n".join(ts.notes), fontsize=7, color="0.35", va="top")
        return
    height = 0.36
    ax = fig.add_axes((0.20, top - height, 0.33, height - 0.04))
    ys = np.arange(len(rows))[::-1]
    for y, row in zip(ys, rows, strict=True):
        c = PRIOR_COLOR if row.prior else MODEL_COLOR
        ax.errorbar(
            row.prediction,
            y,
            xerr=row.cv_mae if not math.isnan(row.cv_mae) else None,
            fmt="o",
            ms=4,
            color=c,
            ecolor=c,
            elinewidth=1,
            capsize=2,
        )
    if ts.reference is not None:
        ax.axvline(ts.reference, color=REF_COLOR, lw=1.2, ls="--")
        ax.text(
            ts.reference,
            len(rows) - 0.4,
            f" {ts.reference_label}",
            color=REF_COLOR,
            fontsize=7,
            va="bottom",
        )
    ax.axvline(ts.offset, color="0.6", lw=0.8, ls=":")
    ax.set_yticks(ys, [r.name for r in rows], fontsize=7)
    ax.set_ylim(-0.7, len(rows) - 0.1)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_xlabel(f"{target} [mmHg] - experimental model output, bar = MAE", fontsize=7)
    ax.set_title(f"{target}: prediction per model", fontsize=9, loc="left")

    lines = [
        f"{'model':<17s}{'pred':>7s}{'MAE':>7s}{'r':>7s}"
        + ("" if ts.reference is None else f"{'|err|':>7s}")
    ]
    for row in rows:
        mark = "*" if row.error_kind == "fixed" else " "
        line = (
            f"{row.name[:17]:<17s}{_fmt(row.prediction):>7s}{_fmt(row.cv_mae):>6s}{mark}"
            f"{_fmt(row.cv_r, 2):>7s}"
        )
        if ts.reference is not None:
            line += f"{_fmt(abs(row.prediction - ts.reference)):>7s}"
        lines.append(line)
    fig.text(
        0.58,
        top - 0.02,
        "\n".join(lines),
        fontsize=6.8,
        family="monospace",
        va="top",
        linespacing=1.4,
    )
    info = [
        "MAE, r: time-blocked cross-validation on the training pairs;",
        "* prior as shipped: error on all pairs (it is not trained on them)",
        f"training pairs: {len(ts.y_resid)}   personal offset: {_fmt(ts.offset)}",
        f"{ts.reference_label}: {_fmt(ts.reference)}"
        if ts.reference is not None
        else "no reference value for this recording",
        *ts.notes,
    ]
    import textwrap

    info = [w for line in info for w in textwrap.wrap(line, 62, subsequent_indent="  ")]
    fig.text(
        0.58,
        top - 0.035 - 0.0116 * len(lines),
        "\n".join(info),
        fontsize=6.5,
        color="0.35",
        va="top",
        linespacing=1.4,
    )


def model_page(ctx: ReportContext, subject, source: ModelSource) -> None:
    local = subject.t0_unix
    from datetime import datetime

    when = datetime.fromtimestamp(local)
    fig = ctx.new_page(f"Model outputs for {when:%Y-%m-%d %H:%M:%S}")
    fig.text(
        0.06,
        0.94,
        f"{subject.record_id}   training and reference: {source.label}\n"
        "Each model is trained on all other recordings; its error comes from time-blocked "
        "cross-validation on that training data.",
        fontsize=7.5,
        color="0.3",
        va="top",
        linespacing=1.4,
    )
    fig.text(
        0.06,
        0.912,
        "Experimental output of research models, shown with their error. Not a measurement, "
        "not for any medical purpose.",
        fontsize=7.5,
        color=REF_COLOR,
        va="top",
    )
    use_prior = bool(ctx.options.get("prior", True))
    n_blocks = int(ctx.options.get("n_blocks", 5))
    alpha = float(ctx.options.get("finetune_alpha", 10.0))
    top = 0.875
    for target in TARGETS:
        try:
            ts = source.training_set(subject, target)
            x = _subject_features(subject, ts.feature_names)
            _target_block(fig, top, target, ts, _rows(ts, x, target, n_blocks, use_prior, alpha))
        except ValueError as e:
            fig.text(0.08, top - 0.03, f"{target}: no model output ({e})", fontsize=8)
        top -= 0.42
    ctx.save(fig)


def models_section(ctx: ReportContext) -> None:
    """One page per recording in ``ctx.recordings`` with every model's output."""
    source: Any = ctx.options.get("model_source")
    if source is None:
        source = CuffSource(
            ctx.store,
            exclude_tags=tuple(ctx.options.get("exclude_tags", ())),
            calib_window=ctx.options.get("calib_window"),
        )
    if not ctx.recordings:
        fig = ctx.new_page("Model outputs")
        fig.text(0.5, 0.5, "no recordings selected", ha="center", fontsize=10)
        ctx.save(fig)
        return
    for raw in ctx.recordings:
        model_page(ctx, raw, source)
