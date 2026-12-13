import numpy as np
import pytest

from ppgwb.devices.base import RawRecording, ReferenceValue
from ppgwb.recording import assess


def _pulse(fs=100.0, secs=30, hr_hz=1.1):
    t = np.arange(int(secs * fs)) / fs
    phase = (t * hr_hz) % 1.0
    wave = np.exp(-((phase - 0.25) ** 2) / 0.006) + 0.3 * np.exp(-((phase - 0.55) ** 2) / 0.01)
    return wave.astype(np.float32)


def _rec(ts, hr_hz=1.1):
    return RawRecording(
        "example",
        float(ts),
        100.0,
        _pulse(hr_hz=hr_hz),
        meta={"standardized": True},
        record_id=f"r:{ts}",
    )


def _ref(ts, sys, tag=None, ok=True):
    meta = {"ok": ok}
    if tag:
        meta["tag"] = tag
    return ReferenceValue("hilo_cuff", float(ts), {"sys": float(sys), "dia": 80.0}, meta)


def _dataset(n=24, tag_last=4):
    """n pairs over many days; the last `tag_last` carry the 'check' tag."""
    records, refs = [], []
    day = 86400
    for k in range(n):
        ts = 1_800_000_000 + k * (day // 2)
        hr = 1.0 + (k % 6) * 0.05  # vary so features and target co-vary
        records.append(_rec(ts, hr_hz=hr))
        refs.append(_ref(ts + 1, sys=110 + (k % 6) * 6, tag="check" if k >= n - tag_last else None))
    return records, refs


def test_assess_splits_and_reports_all_models():
    records, refs = _dataset()
    a = assess(records, refs, target="sys", assess_tag="check", tol_s=5)
    assert a.n_assess == 4 and a.n_train == 20
    names = {r.model for r in a.rows}
    assert {
        "mean",
        "ridge(all)",
        "topk-ridge",
        "random-forest",
        "krr(rbf)",
        "avg(krr+rf)",
        "moe(sqi)",
    } <= names
    # every row is a complete agreement record on the 4 assessment pairs
    for r in a.rows:
        assert r.n == 4 and np.isfinite(r.mae) and 0 <= r.within10 <= 100
    # rows are sorted best-MAE first
    assert a.rows == sorted(a.rows, key=lambda r: r.mae)


def test_assess_excludes_assessment_recordings_from_training():
    records, refs = _dataset()
    a = assess(records, refs, target="sys", assess_tag="check", tol_s=5)
    assert a.n_train + a.n_assess == len(records)  # no recording counted twice


def test_assess_drops_failed_cuff():
    records, refs = _dataset(n=24, tag_last=4)
    refs[-1] = _ref(refs[-1].t_unix, sys=130, tag="check", ok=False)  # a failed assessment reading
    a = assess(records, refs, target="sys", assess_tag="check", tol_s=5)
    assert a.n_assess == 3


def test_assess_needs_tagged_readings():
    records, refs = _dataset(tag_last=0)
    with pytest.raises(ValueError, match="no cuff readings tagged"):
        assess(records, refs, target="sys", assess_tag="check", tol_s=5)


def test_assess_bias_sign_and_within_thresholds():
    # a constant 'mean' model on a tight assessment set: bias and within-% are well defined
    records, refs = _dataset()
    a = assess(records, refs, target="sys", assess_tag="check", tol_s=5)
    mean_row = next(r for r in a.rows if r.model == "mean")
    assert np.isfinite(mean_row.bias) and mean_row.within15 >= mean_row.within5


def test_assess_with_base_adds_prior_rows():
    from ppgwb.features import FEATURE_KEYS
    from ppgwb.models.portable import RidgeBaseModel

    records, refs = _dataset()
    rng = np.random.default_rng(0)  # a base over the full feature vector
    d = len(FEATURE_KEYS)
    base = RidgeBaseModel.fit(
        rng.standard_normal((50, d)),
        rng.standard_normal(50),
        target="sys",
        alpha=10.0,
        feature_names=list(FEATURE_KEYS),
    )
    a = assess(
        records, refs, target="sys", assess_tag="check", tol_s=5, base=base, finetune_alpha=10.0
    )
    names = {r.model for r in a.rows}
    assert "base(prior)" in names and "base(ft a=10)" in names
    for r in a.rows:
        assert np.isfinite(r.mae)
