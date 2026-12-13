import numpy as np

from ppgwb.features.beats import msptdfast
from ppgwb.features.timing import timing_features
from ppgwb.models.validation import blocked_time_splits


def test_msptdfast_finds_beats(synthetic_ppg):
    sig, fs, hr = synthetic_ppg
    peaks, _ = msptdfast(sig, fs)
    expected = 30 * hr / 60
    assert abs(len(peaks) - expected) <= 2
    feats = timing_features(peaks, fs)
    assert abs(feats["hr_mean"] - hr) < 2


def test_blocked_splits_cover_all():
    t = np.random.default_rng(1).permutation(50)
    seen = np.concatenate([test for _, test in blocked_time_splits(t, 5)])
    assert sorted(seen) == list(range(50))
    for train, test in blocked_time_splits(t, 5):
        assert not set(train) & set(test)
