import datetime as dt

import pytest

from ppgwb.devices.base import RawRecording
from ppgwb.labeling import pair_by_time, read_reference_csv, write_reference_csv


def _local(s: str) -> float:
    return dt.datetime.fromisoformat(s).timestamp()


def test_point_and_interval_rows(tmp_path):
    f = tmp_path / "v.csv"
    f.write_text(
        "time,start,end,sys,dia,hr,tag\n"
        "2026-12-13 08:15,,,128,79,64,check\n"
        ",2026-12-13 09:00,2026-12-13 10:00,131,80,,\n"
        "2026-12-13 11:00,,,,,,\n"  # no values: skipped
    )
    refs = read_reference_csv(f, device="app")
    assert len(refs) == 2
    p, iv = refs
    assert p.t_unix == _local("2026-12-13 08:15") and p.values == {"sys": 128, "dia": 79, "hr": 64}
    assert p.meta["kind"] == "point" and p.meta["tag"] == "check" and p.device == "app"
    assert iv.meta["kind"] == "interval" and iv.t_unix == _local("2026-12-13 09:30")


def test_mapping_semicolon_decimal_comma_and_zones(tmp_path):
    f = tmp_path / "v.csv"
    f.write_text("Datum;Systole;Diastole\n2026-12-13T08:15:00+01:00;128,5;79\n1797149700;120;75\n")
    refs = read_reference_csv(f, columns={"time": "Datum", "sys": "Systole", "dia": "Diastole"})
    assert refs[0].values == {"sys": 128.5, "dia": 79.0}
    assert refs[0].t_unix == dt.datetime(2026, 12, 13, 7, 15, tzinfo=dt.UTC).timestamp()
    assert refs[1].t_unix == 1797149700.0


def test_errors_name_the_problem(tmp_path):
    f = tmp_path / "v.csv"
    f.write_text("when,sys\n2026-12-13 08:15,128\n")
    with pytest.raises(ValueError, match="time"):
        read_reference_csv(f)
    with pytest.raises(ValueError, match="not in the file"):
        read_reference_csv(f, columns={"time": "missing"})
    f.write_text("time,sys\nyesterday,128\n")
    with pytest.raises(ValueError, match="line 2"):
        read_reference_csv(f)


def test_roundtrip_and_interval_values_are_not_paired(tmp_path):
    f = tmp_path / "v.csv"
    f.write_text(
        "time,start,end,sys\n2026-12-13 08:15,,,128\n,2026-12-13 08:00,2026-12-13 09:00,130\n"
    )
    refs = read_reference_csv(f)
    back = read_reference_csv(write_reference_csv(tmp_path / "out.csv", refs[:1]))
    assert back[0].t_unix == refs[0].t_unix and back[0].values == refs[0].values
    rec = RawRecording(
        device="hilo_band",
        t0_unix=_local("2026-12-13 08:30"),
        fs=100.0,
        samples=[[0] * 10],
        channel_names=["ppg0"],
    )
    assert pair_by_time([rec], refs, tol_s=3600)[0].reference.values == {"sys": 128}
    assert pair_by_time([rec], refs[1:], tol_s=3600) == []
