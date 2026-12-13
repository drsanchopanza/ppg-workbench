import pytest

from ppgwb.devices.base import ReferenceValue
from ppgwb.labeling import personal_offset, split_calibration, subtract_offset


def _ref(t, sys, dia, hr=None):
    v = {"sys": sys, "dia": dia}
    if hr is not None:
        v["hr"] = hr
    return ReferenceValue("hilo_cuff", float(t), v)


def test_personal_offset_is_median():
    refs = [_ref(0, 130, 85), _ref(10, 134, 80), _ref(20, 138, 90)]
    off = personal_offset(refs)
    assert off == {"sys": 134.0, "dia": 85.0}


def test_split_calibration_by_count():
    refs = [_ref(t, 130 + t, 80) for t in range(5)]
    cal, trend = split_calibration(refs, n_cal=2)
    assert [r.t_unix for r in cal] == [0.0, 1.0]
    assert [r.t_unix for r in trend] == [2.0, 3.0, 4.0]


def test_split_calibration_by_time():
    refs = [_ref(t, 130, 80) for t in (0, 5, 10, 15)]
    cal, trend = split_calibration(refs, cal_until_unix=5)
    assert len(cal) == 2 and len(trend) == 2


def test_split_calibration_by_window():
    refs = [_ref(t, 130, 80) for t in (0, 5, 10, 15, 20)]
    cal, trend = split_calibration(refs, window=(5, 15))
    assert [r.t_unix for r in cal] == [5.0, 10.0, 15.0]
    assert [r.t_unix for r in trend] == [0.0, 20.0]


def test_split_calibration_requires_exactly_one_arg():
    refs = [_ref(t, 130, 80) for t in range(3)]
    with pytest.raises(ValueError, match="exactly one"):
        split_calibration(refs)
    with pytest.raises(ValueError, match="exactly one"):
        split_calibration(refs, n_cal=1, cal_until_unix=0)
    with pytest.raises(ValueError, match="exactly one"):
        split_calibration(refs, n_cal=1, window=(0, 1))


def test_personal_offset_resting_window():
    # a stray high reading outside the resting window must not move the baseline
    refs = [_ref(0, 128, 78), _ref(100, 130, 80), _ref(110, 132, 82), _ref(500, 180, 110)]
    off = personal_offset(refs, window=(100, 110))
    assert off == {"sys": 131.0, "dia": 81.0}


def test_personal_offset_window_min_n_guards_thin_window():
    refs = [_ref(0, 128, 78), _ref(100, 130, 80)]
    with pytest.raises(ValueError, match="at least 3"):
        personal_offset(refs, window=(90, 120), min_n=3)


def test_subtract_offset_residual_and_passthrough():
    refs = [_ref(30, 140, 88, hr=60)]
    res = subtract_offset(refs, {"sys": 134.0, "dia": 85.0})
    assert res[0].values["sys"] == 6.0  # residual over baseline
    assert res[0].values["dia"] == 3.0
    assert res[0].values["hr"] == 60  # non-calibrated key passes through
    assert res[0].meta["calibration_offset"] == {"sys": 134.0, "dia": 85.0}


def test_subtract_offset_leaves_absent_key_untouched():
    refs = [_ref(30, 140, 88)]
    res = subtract_offset(refs, {"sys": 134.0})  # no dia offset
    assert res[0].values["sys"] == 6.0
    assert res[0].values["dia"] == 88  # unchanged, no offset for it


def test_no_leakage_pattern_end_to_end():
    # earliest two define the baseline; the rest become residuals over it
    refs = [_ref(t, 130 + t, 80 + t) for t in range(6)]
    cal, trend = split_calibration(refs, n_cal=2)
    off = personal_offset(cal)
    res = subtract_offset(trend, off)
    assert off["sys"] == 130.5
    assert [round(r.values["sys"], 1) for r in res] == [1.5, 2.5, 3.5, 4.5]
