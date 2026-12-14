import struct

from ppgwb.devices.hilo_band.context import (
    assemble_streams,
    decode_packets,
    parse_records,
    windows,
)

T0 = 1_765_000_000  # an arbitrary window end


def rec(typ: int, t: int, values: list[int], signed: tuple[int, ...] = ()) -> bytes:
    body = b"".join(struct.pack("<h" if i in signed else "<H", v) for i, v in enumerate(values))
    return bytes([typ, 4 + len(body)]) + struct.pack("<I", t) + body


def window(t: int, walk=10, run=0, other=5, sleep=0) -> bytes:
    return (
        rec(0x81, t, [walk, run, -6, other], signed=(2,))
        + rec(0x80, t, [0, sleep, 100, 20, 0, 480 - sleep])
        + rec(0x82, t, [480, 90, 20, 0, 10, 0, 0])
    )


def packets(stream: bytes, size: int = 40, first_seq: int = 1) -> list[bytes]:
    chunks = [stream[i : i + size] for i in range(0, len(stream), size)]
    return [bytes([0x02, first_seq + k, 0, 0]) + c for k, c in enumerate(chunks)]


def test_records_split_across_packets_are_joined():
    stream = b"".join(window(T0 + 600 * k) for k in range(5))
    pk = packets(stream, size=37)  # boundaries fall inside records
    ws = windows(decode_packets(pk))
    assert [w.t_end for w in ws] == [T0 + 600 * k for k in range(5)]
    assert all(w.walk_steps == 10 and w.other_steps == 5 for w in ws)


def test_growing_last_packet_with_unwritten_tail_is_replaced():
    stream = window(T0) + window(T0 + 600)
    full = packets(stream, size=200)[0]
    partial = full[:30] + b"\xff\xff\xff"  # read while being written
    ws = windows(decode_packets([partial, full]))
    assert [w.t_end for w in ws] == [T0, T0 + 600]


def test_sequence_restart_starts_a_new_period():
    first = packets(window(T0) + window(T0 + 600), size=1000)
    second = packets(window(T0 + 1200), size=1000)  # memory emptied: seq starts at 1 again
    streams = assemble_streams(first + second)
    assert len(streams) == 2
    assert [w.t_end for w in windows(decode_packets(first + second))] == [
        T0,
        T0 + 600,
        T0 + 1200,
    ]


def test_missing_packet_is_not_glued_over():
    pk = packets(b"".join(window(T0 + 600 * k) for k in range(4)), size=30)
    del pk[2]
    assert len(assemble_streams(pk)) == 2
    for r in decode_packets(pk):  # whatever survives must be intact
        assert r.t_unix in {T0 + 600 * k for k in range(4)}


def test_window_fields_and_signed_counter():
    pk = packets(window(T0, walk=101, run=1295, other=12, sleep=0) + window(T0 + 600, sleep=480))
    a, b = windows(decode_packets(pk))
    assert (a.walk_steps, a.run_steps, a.other_steps, a.steps) == (101, 1295, 12, 1408)
    assert a.unknown["signed_2"] == -6
    assert (a.still_s, a.light_s, a.moderate_s, a.intense_s) == (480, 90, 20, 0)
    assert (a.sleep_s, a.rest_s, a.charging_s) == (0, 480, 0)
    assert (b.sleep_s, b.rest_s, b.still_s) == (480, 0, 480)  # still includes sleep


def test_charging_window():
    pk = packets(
        rec(0x81, T0, [0, 0, 0, 0])
        + rec(0x80, T0, [600, 0, 0, 0, 0, 0])
        + rec(0x82, T0, [0, 0, 0, 0, 0, 0, 0])
    )
    (w,) = windows(decode_packets(pk))
    assert (w.charging_s, w.sleep_s, w.rest_s, w.still_s, w.steps) == (600, 0, 0, 0, 0)
    assert "state_0" not in w.unknown and "state_5" not in w.unknown


def test_garbage_and_events_are_skipped():
    stream = b"\x00\x00\xff\xff\xff" + rec(0x83, T0 - 30, [2, 4]) + window(T0)
    recs = parse_records(stream)
    assert [r.type for r in recs] == [0x83, 0x81, 0x80, 0x82]
    assert len(windows(recs)) == 1


def test_cli_context(tmp_path, capsys):
    from ppgwb.cli import main
    from ppgwb.io import RawStore

    db = tmp_path / "s.sqlite"
    stream = window(T0) + window(T0 + 600) + window(T0 + 2400)  # two windows missing
    with RawStore(db) as s:
        s.add_context("hilo_band", packets(stream))
    assert main(["--db", str(db), "context"]) == 0
    out = capsys.readouterr().out
    assert "2 window(s) missing" in out
    assert out.splitlines()[0].split()[-2:] == ["rest", "chg"]
    assert main(["--db", str(db), "context", "--daily"]) == 0
    assert "45" in capsys.readouterr().out  # 3 windows x (10 + 0 + 5) steps
    csv_path = tmp_path / "c.csv"
    assert main(["--db", str(db), "context", "--csv", str(csv_path)]) == 0
    lines = csv_path.read_text().splitlines()
    assert lines[0].startswith("window_end,walk_steps,run_steps,other_steps")
    assert "rest_s,charging_s" in lines[0] and "unknown_state_0" not in lines[0]
    assert len(lines) == 4
