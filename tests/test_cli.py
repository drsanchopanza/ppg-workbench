from ppgwb.cli import main


def test_devices_lists_builtin(capsys):
    assert main(["devices"]) == 0
    out = capsys.readouterr().out
    assert "hilo_band" in out and "hilo_cuff" in out


def test_list_and_export(tmp_path, capsys):
    import numpy as np

    from ppgwb.devices.base import RawRecording
    from ppgwb.io import RawStore

    db = tmp_path / "s.sqlite"
    with RawStore(db) as store:
        store.add(
            [
                RawRecording(
                    "hilo_band",
                    1_800_000_000,
                    100.0,
                    np.arange(3000),
                    record_id="hilo_band:stored:1800000000",
                )
            ]
        )
    assert main(["--db", str(db), "list"]) == 0
    assert "hilo_band:stored:1800000000" in capsys.readouterr().out
    assert (
        main(
            [
                "--db",
                str(db),
                "export",
                "hilo_band:stored:1800000000",
                str(tmp_path / "rec"),
                "--format",
                "csv",
            ]
        )
        == 0
    )
    lines = (tmp_path / "rec.csv").read_text().splitlines()
    assert lines[0] == "time_s,ppg" and lines[2] == "0.010,-1"
