from datetime import UTC

import numpy as np
import pytest

from ppgwb.features import FEATURE_KEYS, extract_features, features_from_record
from ppgwb.features.morphology import mean_beat, split_widths, width_at


def test_extract_full_vector(synthetic_ppg):
    sig, fs, hr = synthetic_ppg
    feats = extract_features(sig, fs)
    assert set(feats) == set(FEATURE_KEYS)
    assert abs(feats["hr_mean"] - hr) < 2
    assert feats["t_rise_s"] > 0 and feats["t_decay50_s"] > 0 and feats["t_dia_s"] > 0
    assert 0.0 < feats["rise_frac"] < 1.0
    assert feats["w75_s"] < feats["w50_s"] < feats["w25_s"]  # widths grow toward the base
    assert 0.0 <= feats["area_sys_frac"] <= 1.0
    assert feats["quality"] > 0.8  # clean signal: beats match the mean wave


def test_too_few_beats_gives_nan():
    fs = 100.0
    flat = np.zeros(int(5 * fs))
    feats = extract_features(flat, fs)
    assert np.isnan(feats["t_rise_s"]) and np.isnan(feats["hr_mean"])
    assert feats["signal_std"] == 0.0


def test_width_and_split_on_triangle():
    fs = 100.0
    # symmetric triangle peaking at index 50
    wn = np.concatenate([np.linspace(0, 1, 51), np.linspace(1, 0, 51)[1:]])
    assert width_at(wn, 0.5, fs) == pytest.approx(0.5, abs=0.02)
    sw = split_widths(wn, int(np.argmax(wn)), fs)
    assert sw["dtst50"] == pytest.approx(1.0, abs=0.05)  # symmetric -> rise == decay


def test_mean_beat_shapes(synthetic_ppg):
    from ppgwb.features.beats.detect import detect_beats

    sig, fs, _ = synthetic_ppg
    _, _, feet = detect_beats(sig, fs)
    w, beats = mean_beat(sig, feet, fs)
    assert w is not None and beats.ndim == 2 and beats.shape[1] == len(w)


def test_features_from_record(synthetic_ppg):
    from datetime import datetime

    from ppgwb import ChannelInfo, DeviceInfo, PPGRecord

    sig, fs, _ = synthetic_ppg
    rec = PPGRecord(
        sig,
        fs,
        datetime(2026, 1, 1, 14, 30, tzinfo=UTC),
        [ChannelInfo("ppg")],
        DeviceInfo("synthetic"),
    )
    feats = features_from_record(rec, with_time_of_day=True)
    assert "hour_sin" in feats and abs(feats["hour_sin"] ** 2 + feats["hour_cos"] ** 2 - 1) < 1e-9
    assert set(FEATURE_KEYS) <= set(feats)
