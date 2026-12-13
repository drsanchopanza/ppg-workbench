import numpy as np

from ppgwb.features import QUALITY_KEYS, signal_quality


def test_quality_on_clean_signal(synthetic_ppg):
    sig, fs, _ = synthetic_ppg
    q = signal_quality(sig, fs)
    assert set(q) == set(QUALITY_KEYS)
    assert q["template_match"] > 0.8  # consistent beats
    assert 0.0 <= q["beat_fraction"] <= 1.0


def test_quality_on_noise():
    fs = 100.0
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(int(30 * fs))
    q = signal_quality(noise, fs)
    # noise has no consistent pulse: template match is far worse than a clean signal
    assert np.isnan(q["template_match"]) or q["template_match"] < 0.8
