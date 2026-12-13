"""Generate the figures used in docs/processing.md and docs/features.md.

    python docs/figures/make_figures.py            # writes the PNGs next to this script

Uses the bundled, de-identified recordings in examples/data and benchmarks/cuff-agreement/data,
and the same functions as the package, so the figures show what the code actually does.
Needs the ml extra:  pip install -e ".[ml]"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ppgwb import PPGRecord
from ppgwb.features import features_from_record, signal_quality
from ppgwb.features.beats.detect import detect_beats
from ppgwb.features.morphology import lowpass_shape, mean_beat
from ppgwb.features.timing import clean_ibi
from ppgwb.standardize.pipeline import standard_pipeline

ROOT = Path(__file__).parents[2]
CLEAN = ROOT / "examples" / "data" / "sample-05"
DISTURBED = ROOT / "benchmarks" / "cuff-agreement" / "data" / "rec-10"
BLUE, RED, GREY = "#1f4e79", "#c0392b", "0.55"
FOOTER = "Example recording (de-identified). Research software, not a medical device."


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.titleweight": "bold"})
    return plt


def _save(fig, path: Path) -> None:
    fig.text(0.01, 0.005, FOOTER, fontsize=6.5, color="0.45")
    fig.savefig(path, dpi=110)
    print(f"wrote {path}")


def processing_steps(rec: PPGRecord, out: Path) -> None:
    """Device values -> standardized -> timing path (band-pass) and shape path (low-pass)."""
    plt = _plt()
    fs = rec.fs
    device = -rec.signal[0]  # the bundled data is stored inverted (peaks up): undo for display
    std = standard_pipeline(rec).signal[0]
    filt, peaks, feet = detect_beats(rec.signal[0], fs)
    lp = lowpass_shape(rec.signal[0], fs)
    t = np.arange(len(std)) / fs
    fig, ax = plt.subplots(4, 1, figsize=(8, 7.2), sharex=True)
    ax[0].plot(t, device, color=GREY, lw=0.8)
    ax[0].set_title("1  Device values as delivered (arbitrary units; this band: pulses point down)")
    ax[1].plot(t, std, color=BLUE, lw=0.8)
    ax[1].set_title("2  Standardized: inverted (peaks up), linear trend removed, z-scored")
    ax[2].plot(t, filt, color=BLUE, lw=0.8)
    ax[2].plot(t[peaks], filt[peaks], "^", color=RED, ms=4, label="peaks")
    ax[2].plot(t[feet], filt[feet], "v", color="#2e86c1", ms=4, label="feet (onsets)")
    ax[2].legend(loc="upper right", fontsize=7, frameon=False, ncol=2)
    ax[2].set_title("3  Timing path: band-pass 0.5-8 Hz, beat detection")
    ax[3].plot(t, lp - np.median(lp), color=BLUE, lw=0.8)
    ax[3].set_title("4  Shape path: mild 12 Hz low-pass (keeps the wave shape)")
    ax[3].set_xlabel("time since start [s]")
    for a in ax:
        a.set_yticks([])
        a.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    _save(fig, out / "processing_steps.png")
    plt.close(fig)


def beats_and_intervals(rec: PPGRecord, out: Path) -> None:
    plt = _plt()
    fs = rec.fs
    filt, _peaks, feet = detect_beats(rec.signal[0], fs)
    t = np.arange(len(filt)) / fs
    fig, ax = plt.subplots(
        2, 1, figsize=(8, 4.6), gridspec_kw={"height_ratios": [1.4, 1]}, sharex=True
    )
    ax[0].plot(t, filt, color=BLUE, lw=0.8)
    ax[0].plot(t[feet], filt[feet], "v", color="#2e86c1", ms=4)
    span = filt.max() - filt.min()
    y = filt.min() - 0.12 * span
    for k in (3, 12, 21):
        if k + 1 >= len(feet):
            break
        f0, f1 = feet[k], feet[k + 1]
        for f in (f0, f1):
            ax[0].plot([t[f], t[f]], [filt[f], y], color="0.6", lw=0.6, ls=":")
        ax[0].annotate(
            "",
            (t[f1], y),
            (t[f0], y),
            arrowprops={"arrowstyle": "<->", "lw": 0.8, "shrinkA": 0, "shrinkB": 0},
        )
        ax[0].text(
            (t[f0] + t[f1]) / 2,
            y - 0.1 * span,
            f"{(f1 - f0) / fs * 1000:.0f} ms",
            ha="center",
            va="top",
            fontsize=7,
        )
    ax[0].set_ylim(filt.min() - 0.32 * span, filt.max() + 0.05 * span)
    ax[0].set_title("Band-passed signal with detected feet; inter-beat interval = foot to foot")
    ax[0].set_yticks([])
    ibi = np.diff(feet) / fs * 1000
    ok = clean_ibi(feet, fs) * 1000
    tm = t[feet[1:]]
    ax[1].plot(tm, ibi, "o-", color=BLUE, ms=3, lw=0.8)
    hr = 60000 / np.median(ok)
    ax[1].set_title(
        f"Inter-beat intervals (ms): mean {ok.mean():.0f}, SDNN {ok.std(ddof=1):.0f}, "
        f"RMSSD {np.sqrt(np.mean(np.diff(ok) ** 2)):.0f}  ->  hr_mean {hr:.0f} /min"
    )
    ax[1].set_xlabel("time since start [s]")
    ax[1].set_ylabel("ms")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    _save(fig, out / "beats_intervals.png")
    plt.close(fig)


def pulse_wave_features(rec: PPGRecord, out: Path) -> None:
    """Mean pulse wave with the morphology features, and its 2nd derivative (APG)."""
    plt = _plt()
    fs = rec.fs
    _filt, _peaks, feet = detect_beats(rec.signal[0], fs)
    w, beats = mean_beat(rec.signal[0], feet, fs)
    feats = features_from_record(rec)
    wn = w / w.max()
    n = len(wn)
    ts = np.arange(n) / fs
    ip = int(np.argmax(wn))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.9), gridspec_kw={"width_ratios": [1.5, 1]})
    a = ax[0]
    for b in beats:
        a.plot(ts, b / w.max(), color="0.82", lw=0.6)
    a.fill_between(ts[: ip + 1], 0, np.clip(wn[: ip + 1], 0, None), color=BLUE, alpha=0.12)
    a.plot(ts, wn, color=BLUE, lw=2)
    a.plot(ts[ip], 1, "o", color=RED)
    a.annotate("", (ts[ip], -0.08), (0, -0.08), arrowprops={"arrowstyle": "<->", "lw": 0.8})
    a.text(ts[ip] / 2, -0.17, f"t_rise {feats['t_rise_s']:.2f} s", ha="center")
    above = np.where(wn >= 0.5)[0]
    a.annotate(
        "", (ts[above[-1]], 0.5), (ts[above[0]], 0.5), arrowprops={"arrowstyle": "<->", "lw": 0.8}
    )
    a.text(ts[above[-1]] + 0.02, 0.5, f"w50 {feats['w50_s']:.2f} s", va="center")
    a.text(ts[ip] * 0.35, 0.25, "area up to peak\n(area_sys_frac)", color=BLUE, fontsize=7)
    a.set_title(f"Mean pulse wave over {len(beats)} beats (grey: single beats)")
    a.set_xlabel("time since foot [s]")
    a.set_ylabel("normalized amplitude")
    a.set_ylim(-0.25, 1.15)
    # APG: same rule as features.morphology.shape_features
    acc = np.gradient(np.gradient(wn))
    ia = int(np.argmax(acc[: max(ip + int(0.1 * fs), 5)]))
    ib = ia + int(np.argmin(acc[ia : ia + int(0.25 * fs)]))
    lo = ib + int(0.05 * fs)
    ie = lo + int(np.argmax(acc[lo : int(0.75 * n)]))
    b2 = ax[1]
    b2.plot(ts, acc, color=BLUE, lw=1.2)
    for i, lab in ((ia, "a"), (ib, "b"), (ie, "e")):
        b2.plot(ts[i], acc[i], "o", color=RED, ms=4)
        b2.annotate(lab, (ts[i], acc[i]), (4, 4), textcoords="offset points", color=RED)
    b2.axhline(0, color="0.7", lw=0.6)
    b2.set_title(f"2nd derivative (APG): b/a {feats['apg_ba']:.2f}, e/a {feats['apg_ea']:.2f}")
    b2.set_xlabel("time since foot [s]")
    b2.set_yticks([])
    for x in ax:
        x.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _save(fig, out / "pulse_wave_features.png")
    plt.close(fig)


def quality_compare(clean: PPGRecord, disturbed: PPGRecord, out: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(2, 2, figsize=(9, 4.8), gridspec_kw={"width_ratios": [2.2, 1]})
    for row, (rec, label) in enumerate(((clean, "clean"), (disturbed, "disturbed"))):
        fs = rec.fs
        filt, peaks, feet = detect_beats(rec.signal[0], fs)
        q = signal_quality(rec.signal[0], fs)
        t = np.arange(len(filt)) / fs
        ax[row, 0].plot(t, filt, color=BLUE, lw=0.8)
        ax[row, 0].plot(t[peaks], filt[peaks], "^", color=RED, ms=3)
        ax[row, 0].set_title(
            f"{label}: template_match {q['template_match']:.2f}, "
            f"beat_fraction {q['beat_fraction']:.2f}, skewness_sqi {q['skewness_sqi']:.2f}"
        )
        ax[row, 0].set_yticks([])
        w, beats = mean_beat(rec.signal[0], feet, fs)
        ts = np.arange(len(w)) / fs
        for b in beats:
            ax[row, 1].plot(ts, b, color="0.8", lw=0.6)
        ax[row, 1].plot(ts, w, color=BLUE, lw=1.8)
        ax[row, 1].set_title("beats vs. mean wave")
        ax[row, 1].set_yticks([])
        for a in ax[row]:
            a.spines[["top", "right", "left"]].set_visible(False)
    ax[1, 0].set_xlabel("time since start [s]")
    ax[1, 1].set_xlabel("time since foot [s]")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _save(fig, out / "quality_compare.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(Path(__file__).parent))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    clean = PPGRecord.load(CLEAN)
    processing_steps(clean, out)
    beats_and_intervals(clean, out)
    pulse_wave_features(clean, out)
    quality_compare(clean, PPGRecord.load(DISTURBED), out)


if __name__ == "__main__":
    main()
