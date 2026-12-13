def test_device_status_history(tmp_path):
    from ppgwb.io import RawStore

    with RawStore(tmp_path / "s.sqlite") as s:
        s.add_status("hilo_band", {"battery_pct": 60, "firmware": "G1", "serial": "x"}, at=1000.0)
        s.add_status("hilo_cuff", {"battery_pct": None}, at=1500.0)
        s.add_status("hilo_band", {"battery_pct": 55}, at=2000.0)
        rows = s.status_history()
        assert [(r["device"], r["battery_pct"]) for r in rows] == [
            ("hilo_band", 60),
            ("hilo_cuff", None),
            ("hilo_band", 55),
        ]
        assert rows[0]["firmware"] == "G1" and "serial" not in rows[0]
        assert [r["at"] for r in s.status_history("hilo_band", since_unix=1500)] == [2000.0]
