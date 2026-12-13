"""Section 'recordings': one page per recording.

Shows exactly what the models see: the standardized signal from the device adapter, the beats
found on it, the mean pulse wave, the quality indices and the full feature vector.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ppgwb.report.base import ReportContext

RAW_COLOR = "0.45"
SIG_COLOR = "#1f4e79"
PEAK_COLOR = "#c0392b"
FOOT_COLOR = "#2e86c1"


def _fmt(v: float) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    a = abs(v)
    return f"{v:.3g}" if (a >= 1000 or a < 0.01) and a != 0 else f"{v:.3f}".rstrip("0").rstrip(".")


def recording_page(ctx: ReportContext, raw, channel: int = 0) -> None:
    """Draw one recording on one page."""
    from ppgwb.features import FEATURE_KEYS, extract_features, signal_quality
    from ppgwb.features.beats.detect import detect_beats
    from ppgwb.features.morphology import mean_beat
    from ppgwb.standardize import to_record

    rec = to_record(raw)
    sig = np.asarray(rec.signal[channel], dtype=float)
    fs = rec.fs
    t = np.arange(len(sig)) / fs
    filt, peaks, feet = detect_beats(sig, fs)
    quality = signal_quality(sig, fs)
    feats = extract_features(sig, fs)
    local = rec.t0.astimezone()

    fig = ctx.new_page(f"Recording {local:%Y-%m-%d %H:%M:%S}")
    complete = raw.meta.get("complete", True)
    fig.text(
        0.06,
        0.94,
        f"{raw.record_id}   device {raw.device}   {fs:g} Hz   {len(sig) / fs:.1f} s   "
        f"channel {channel + 1}/{rec.n_channels}"
        f"{'' if complete else '   INCOMPLETE (missing packets)'}",
        fontsize=8,
        color="0.3",
        va="top",
    )
    fig.text(
        0.06,
        0.925,
        "quality: "
        + "   ".join(f"{k} {_fmt(v)}" for k, v in quality.items())
        + f"   beats {len(feet)}",
        fontsize=8,
        color="0.3",
        va="top",
    )

    # 1) native device values
    ax = fig.add_axes((0.08, 0.77, 0.86, 0.12))
    native = np.atleast_2d(np.asarray(raw.samples, dtype=float))
    for k, row in enumerate(native):
        ax.plot(
            np.arange(len(row)) / raw.fs, row, lw=0.6, color=RAW_COLOR if k == channel else "0.75"
        )
    ax.set_title("device values (native, before standardization)", fontsize=8, loc="left")
    ax.tick_params(labelsize=7)
    ax.set_xlim(0, t[-1] if len(t) else 1)

    # 2) standardized signal with beats
    ax = fig.add_axes((0.08, 0.53, 0.86, 0.19))
    bg = ax.twinx()  # own scale: drift would otherwise flatten the beats
    bg.plot(t, sig, lw=0.6, color="0.75")
    bg.set_yticks([])
    ax.set_zorder(bg.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.plot([], [], lw=0.6, color="0.75", label="standardized (own scale)")
    ax.plot(t, filt, lw=0.8, color=SIG_COLOR, label="band-passed 0.5-8 Hz")
    if len(peaks):
        ax.plot(t[peaks], filt[peaks], "^", ms=3.5, color=PEAK_COLOR, label="peaks")
    if len(feet):
        ax.plot(t[feet], filt[feet], "v", ms=3.5, color=FOOT_COLOR, label="feet")
    ax.set_title("standardized signal and detected beats", fontsize=8, loc="left")
    ax.set_xlabel("time since start [s]", fontsize=7)
    ax.set_xlim(0, t[-1] if len(t) else 1)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.5, loc="upper right", ncol=4, frameon=False)

    # 3a) mean pulse wave
    ax = fig.add_axes((0.08, 0.30, 0.40, 0.18))
    wave, beats = mean_beat(sig, feet, fs)
    if wave is not None:
        tb = np.arange(len(wave)) / fs
        for b in beats:
            ax.plot(tb, b, lw=0.4, color="0.8")
        sd = beats.std(axis=0)
        ax.fill_between(tb, wave - sd, wave + sd, color=SIG_COLOR, alpha=0.15, lw=0)
        ax.plot(tb, wave, lw=1.4, color=SIG_COLOR)
        ax.set_title(f"mean pulse wave ({len(beats)} beats, +/- 1 SD)", fontsize=8, loc="left")
    else:
        ax.text(
            0.5,
            0.5,
            "too few clean beats",
            ha="center",
            va="center",
            fontsize=8,
            transform=ax.transAxes,
        )
        ax.set_title("mean pulse wave", fontsize=8, loc="left")
    ax.set_xlabel("time since foot [s]", fontsize=7)
    ax.tick_params(labelsize=7)

    # 3b) beat-to-beat interval
    ax = fig.add_axes((0.56, 0.30, 0.38, 0.18))
    if len(feet) > 2:
        ibi = np.diff(feet) / fs
        ax.plot(t[feet[1:]], ibi * 1000, "o-", ms=2.5, lw=0.8, color=SIG_COLOR)
        ax.set_ylabel("ms", fontsize=7)
    ax.set_title("interval between beats (foot to foot)", fontsize=8, loc="left")
    ax.set_xlabel("time since start [s]", fontsize=7)
    ax.set_xlim(0, t[-1] if len(t) else 1)
    ax.tick_params(labelsize=7)

    # 4) feature vector
    fig.text(0.06, 0.245, "features (as used by the models)", fontsize=8, weight="bold")
    fig.text(0.94, 0.245, "definitions: docs/features.md", fontsize=6.5, color="0.4", ha="right")
    keys = list(FEATURE_KEYS)
    ncol = 3
    per = math.ceil(len(keys) / ncol)
    for c in range(ncol):
        chunk = keys[c * per : (c + 1) * per]
        fig.text(
            0.06 + c * 0.31,
            0.23,
            "\n".join(f"{k:<16s} {_fmt(feats.get(k, float('nan'))):>9s}" for k in chunk),
            fontsize=6.5,
            family="monospace",
            va="top",
            linespacing=1.35,
        )
    ctx.save(fig)


def recordings_section(ctx: ReportContext) -> None:
    """One page per recording in ``ctx.recordings``."""
    if not ctx.recordings:
        fig = ctx.new_page("Recordings")
        fig.text(0.5, 0.5, "no recordings selected", ha="center", fontsize=10)
        ctx.save(fig)
        return
    channel = int(ctx.options.get("channel", 0))
    for raw in ctx.recordings:
        recording_page(ctx, raw, channel=channel)
