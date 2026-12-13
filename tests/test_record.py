from datetime import UTC, datetime

import numpy as np
import pytest

from ppgwb import ChannelInfo, DeviceInfo, PPGRecord
from ppgwb.standardize import pipeline


def make_record(sig, fs=100.0):
    return PPGRecord(
        sig, fs, datetime(2026, 1, 1, tzinfo=UTC), [ChannelInfo("ppg")], DeviceInfo("synthetic")
    )


def test_roundtrip(tmp_path, synthetic_ppg):
    sig, fs, _ = synthetic_ppg
    rec = make_record(sig, fs)
    rec.save(tmp_path / "r")
    back = PPGRecord.load(tmp_path / "r")
    assert back.signal.shape == (1, len(sig))
    np.testing.assert_allclose(back.signal, rec.signal)
    assert back.t0 == rec.t0 and back.fs == fs


def test_rejects_naive_time():
    with pytest.raises(ValueError):
        PPGRecord(np.zeros(10), 100, datetime(2026, 1, 1), [ChannelInfo("ppg")], DeviceInfo("x"))


def test_pipeline_history_and_resample(synthetic_ppg):
    sig, fs, _ = synthetic_ppg
    out = pipeline.standard_pipeline(make_record(sig, fs), fs=50)
    assert out.fs == 50 and out.n_samples == len(sig) // 2
    assert [h.split("(")[0] for h in out.history] == ["resample", "detrend", "zscore"]
    assert abs(out.signal.mean()) < 1e-5
