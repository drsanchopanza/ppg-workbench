"""Section 'predictions': apply already-trained models to each recording.

Nothing is trained here: a saved
:class:`~ppgwb.models.fitted.FittedModelSet` is applied to the recording's features. Without a
model set given, the shipped base prior (B) is used, with the median of the stored reference
readings (the cuff) as personal offset.

If a reference reading (the cuff) was taken within ``reference_tol_s`` of the recording, it is
shown next to the model outputs together with each model's deviation from it - the view to judge
how well the models fit you. The reference is never used for the prediction.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ppgwb.models.fitted import FittedModelSet
    from ppgwb.report.base import ReportContext

SIG_COLOR = "#1f4e79"
REF_COLOR = "#c0392b"


def paired_reference(store, raw, device: str = "hilo_cuff", tol_s: float = 120.0):
    """The OK reference reading closest to the recording start, within ``tol_s``, else None."""
    if store is None:
        return None
    best, best_dt = None, tol_s
    for r in store.list_references(device, limit=100000):
        meta = r.get("meta", {})
        if not meta.get("ok", True) or meta.get("kind") == "interval":
            continue
        dt = abs(r["t_unix"] - raw.t0_unix)
        if dt <= best_dt:
            best, best_dt = r, dt
    return best


def _ref_label(device: str) -> str:
    return "cuff" if device == "hilo_cuff" else "reference"


def _default_model_set(
    store, exclude_tags=("check",), exclude_t=None, device: str = "hilo_cuff"
) -> FittedModelSet:
    """Shipped prior + median offset of the stored reference readings (default: the cuff).

    Readings tagged with ``exclude_tags`` and the reading at ``exclude_t`` (the reference the
    page compares against) never enter the offset, so the comparison stays independent.
    """
    from ppgwb.devices.base import ReferenceValue
    from ppgwb.labeling import personal_offset
    from ppgwb.models.fitted import prior_model_set

    offsets = []
    if store is not None:
        refs = [
            ReferenceValue(r["device"], r["t_unix"], r["values"], r.get("meta", {}))
            for r in store.list_references(device, limit=100000)
        ]
        refs = [
            r
            for r in refs
            if r.meta.get("ok", True)
            and r.meta.get("tag") not in exclude_tags
            and r.t_unix != exclude_t
        ]
        if refs:
            offsets = [(float("-inf"), personal_offset(refs))]
    ms = prior_model_set(offsets)
    ms.meta["offset_note"] = f"median of your {_ref_label(device)} readings, not the compared one"
    return ms


def _fmt(v: float, nd: int = 0) -> str:
    return "-" if v is None or math.isnan(v) else f"{v:.{nd}f}"


def prediction_page(
    ctx: ReportContext,
    raw,
    ms: FittedModelSet,
    channel: int = 0,
    reference: dict | None = None,
    ref_label: str = "cuff",
) -> None:
    from ppgwb.features import features_from_record, signal_quality
    from ppgwb.features.beats.detect import detect_beats
    from ppgwb.standardize import to_record

    rec = to_record(raw)
    sig = np.asarray(rec.signal[channel], dtype=float)
    fs = rec.fs
    t = np.arange(len(sig)) / fs
    filt, peaks, feet = detect_beats(sig, fs)
    feats = features_from_record(rec, channel=channel)
    q = signal_quality(sig, fs)
    when = datetime.fromtimestamp(raw.t0_unix)
    preds = ms.predict(feats, raw.t0_unix)

    fig = ctx.new_page(f"Model outputs for {when:%Y-%m-%d %H:%M:%S}")
    fig.text(
        0.06,
        0.94,
        f"{raw.record_id}   {len(sig) / fs:.0f} s at {fs:g} Hz   "
        f"beats {len(feet)}   quality {q['template_match']:.2f}",
        fontsize=8,
        color="0.3",
        va="top",
    )

    ax = fig.add_axes((0.08, 0.68, 0.86, 0.22))
    ax.plot(t, filt, lw=0.8, color=SIG_COLOR)
    if len(peaks):
        ax.plot(t[peaks], filt[peaks], "^", ms=3, color="#c0392b")
    ax.set_title("PPG (band-passed) with detected beats", fontsize=8, loc="left")
    ax.set_xlabel("time since start [s]", fontsize=7)
    ax.set_yticks([])
    ax.set_xlim(0, t[-1] if len(t) else 1)
    ax.tick_params(labelsize=7)

    targets = [x for x in ("sys", "dia") if x in preds]
    names = sorted(
        {n for x in targets for n in preds[x]},
        key=lambda n: (
            math.isnan(ms.typical_error.get("sys", {}).get(n, math.nan)),
            ms.typical_error.get("sys", {}).get(n, math.nan),
        ),
    )
    offsets = {x: ms.offset_at(raw.t0_unix, x) for x in targets}
    residual_only = all(v is None for v in offsets.values())
    unit = "deviation from baseline [mmHg]" if residual_only else "[mmHg]"

    ref = {x: (reference or {}).get("values", {}).get(x) for x in targets}
    has_ref = (
        reference is not None and not residual_only and any(v is not None for v in ref.values())
    )
    if has_ref:
        names.sort(
            key=lambda n: np.nanmean(
                [abs(preds[x][n] - ref[x]) for x in targets if ref[x] is not None and n in preds[x]]
            )
        )

    head = f"{'model':<20s}" + "".join(f"{x:>7s}" for x in targets)
    if has_ref:
        head += "".join(f"{'d' + x:>8s}" for x in targets)
    head += "     typical error"
    lines = [head, "-" * len(head)]
    if has_ref:
        lines.append(
            f"{ref_label if ref_label == 'reference' else ref_label + ' (reference)':<20s}"
            + "".join(f"{_fmt(ref[x]):>7s}" for x in targets)
        )
        lines.append("")
    for n in names:
        line = f"{n:<20s}" + "".join(f"{_fmt(preds[x].get(n, math.nan)):>7s}" for x in targets)
        if has_ref:
            line += "".join(
                f"{_fmt(preds[x].get(n, math.nan) - ref[x]) if ref[x] is not None else '-':>8s}"
                for x in targets
            )
        err = " / ".join(_fmt(ms.typical_error.get(x, {}).get(n, math.nan), 1) for x in targets)
        lines.append(f"{line}     +/- {err}")
    title = (
        f"Model outputs compared with the {ref_label} reading"
        if has_ref
        else "What the trained models say"
    )
    fig.text(0.08, 0.62, f"{title} {unit}", fontsize=10, weight="bold")
    fig.text(
        0.08, 0.595, "\n".join(lines), fontsize=8.5, family="monospace", va="top", linespacing=1.55
    )
    y = 0.595 - 0.0185 * (len(lines) + 1)

    if has_ref:
        ax2 = fig.add_axes((0.10, y - 0.115, 0.80, 0.09))
        for k, x in enumerate(t for t in targets if ref[t] is not None):
            d = [preds[x][n] - ref[x] for n in names if n in preds[x]]
            ax2.scatter(d, [k] * len(d), s=14, color=SIG_COLOR, zorder=3)
        ax2.axvline(0, color=REF_COLOR, lw=1.2, ls="--")
        lim = (
            max(
                5.0,
                *(
                    abs(preds[x][n] - ref[x])
                    for x in targets
                    if ref[x] is not None
                    for n in names
                    if n in preds[x]
                ),
            )
            * 1.15
        )
        ax2.set_xlim(-lim, lim)
        tgt = [t for t in targets if ref[t] is not None]
        ax2.set_yticks(range(len(tgt)), tgt, fontsize=8)
        ax2.set_ylim(-0.6, len(tgt) - 0.4)
        ax2.tick_params(labelsize=7)
        ax2.set_xlabel(
            f"model output minus {ref_label} reading [mmHg] (one dot per model)", fontsize=7
        )
        y -= 0.165

    info = [f"models: {ms.label}"]
    n_train = ms.meta.get("n_train")
    if n_train:
        info.append("trained on " + ", ".join(f"{k} {v} pairs" for k, v in n_train.items()))
    if residual_only:
        info.append("no personal offset known: values are deviations from your baseline")
    else:
        info.append(
            "personal offset added: "
            + ", ".join(f"{x} {_fmt(v)}" for x, v in offsets.items() if v is not None)
            + (f" ({ms.meta['offset_note']})" if ms.meta.get("offset_note") else "")
        )
    if has_ref and reference is not None:
        when_ref = datetime.fromtimestamp(reference["t_unix"])
        dt = reference["t_unix"] - raw.t0_unix
        tag = reference.get("meta", {}).get("tag")
        info.append(
            f"{ref_label} reading at {when_ref:%H:%M:%S} ({dt:+.0f} s from the recording start)"
            + (f", tag '{tag}'" if tag else "")
            + "; it is not used for the prediction"
        )
        info.append(
            f"d = model output minus {ref_label} reading. One reading says little; judge the "
            "fit over many recordings, ideally across different conditions"
        )
    info.append(
        "typical error: mean absolute error in cross-validation when the models were "
        "trained ('-' = not available)"
    )
    info.append(
        "Experimental output of research models. Not a measurement, not for any medical purpose."
    )
    fig.text(0.08, y, "\n".join(info), fontsize=7.5, color="0.35", va="top", linespacing=1.5)
    ctx.save(fig)


def predictions_section(ctx: ReportContext) -> None:
    """One page per recording: the trained models' outputs for it."""
    given = ctx.options.get("model_set")
    exclude = tuple(ctx.options.get("exclude_tags") or ("check",))
    if not ctx.recordings:
        fig = ctx.new_page("Model outputs")
        fig.text(0.5, 0.5, "no recordings selected", ha="center", fontsize=10)
        ctx.save(fig)
        return
    channel = int(ctx.options.get("channel", 0))
    ref_device = ctx.options.get("reference_device", "hilo_cuff")
    tol = float(ctx.options.get("reference_tol_s", 120.0))
    for raw in ctx.recordings:
        ref = paired_reference(ctx.store, raw, ref_device, tol)
        ms = given or _default_model_set(
            ctx.store, exclude, ref["t_unix"] if ref else None, ref_device
        )
        prediction_page(
            ctx, raw, ms, channel=channel, reference=ref, ref_label=_ref_label(ref_device)
        )
