import numpy as np

from ppgwb.devices.base import RawRecording, ReferenceValue
from ppgwb.recording import coverage, record_quality


def _pulse(fs=100.0, secs=30, hr_hz=1.1):
    t = np.arange(int(secs * fs)) / fs
    phase = (t * hr_hz) % 1.0
    wave = np.exp(-((phase - 0.25) ** 2) / 0.006) + 0.3 * np.exp(-((phase - 0.55) ** 2) / 0.01)
    return wave.astype(np.float32)


def _rec(ts, sig):
    return RawRecording(
        "example", float(ts), 100.0, sig, meta={"standardized": True}, record_id=f"r:{ts}"
    )


def _ref(ts, sys, dia=80.0, ok=True):
    return ReferenceValue("hilo_cuff", float(ts), {"sys": sys, "dia": dia}, {"ok": ok})


def test_record_quality_high_for_clean_pulse():
    assert record_quality(_rec(0, _pulse())) > 0.9


def test_coverage_counts_and_spread():
    day = 86400
    records, refs = [], []
    for k in range(24):  # enough pairs, over many days, with spread
        ts = 1_800_000_000 + k * (day // 2)
        records.append(_rec(ts, _pulse()))
        refs.append(_ref(ts + 1, sys=120 + (k % 6) * 5))
    cov = coverage(records, refs, target="sys", tol_s=5)
    assert cov.n_pairs == 24 and cov.n_usable == 24
    assert cov.n_days >= 3
    assert cov.target_min == 120 and cov.target_max == 145
    assert cov.target_sd and cov.target_sd > 6
    assert "sufficient" in " ".join(cov.verdict())


def test_coverage_flags_failed_cuff_and_no_spread():
    records, refs = [], []
    for k in range(4):
        ts = 1_800_000_000 + k * 60  # all in one short window, same value
        records.append(_rec(ts, _pulse()))
        refs.append(_ref(ts + 1, sys=130.0, ok=(k != 0)))  # first cuff reading failed
    cov = coverage(records, refs, target="sys", tol_s=5)
    assert cov.n_failed_cuff == 1
    assert cov.n_usable == 3
    v = " ".join(cov.verdict())
    assert "spread" in v and "day" in v


def test_coverage_excludes_low_quality():
    records, refs = [], []
    rng = np.random.default_rng(0)
    for k in range(4):
        ts = 1_800_000_000 + k * 86400
        sig = rng.standard_normal(3000).astype(np.float32)  # noise -> low template match
        records.append(_rec(ts, sig))
        refs.append(_ref(ts + 1, sys=120 + 5 * k))
    cov = coverage(records, refs, target="sys", tol_s=5)
    assert cov.n_low_quality >= 1
    assert cov.n_usable < cov.n_pairs
