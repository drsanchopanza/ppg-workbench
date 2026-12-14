"""Decode the Hilo band's context data (activity, steps, sleep per 10-minute window).

EXPERIMENTAL. The raw packets are stored by ``ppgwb read hilo_band --context``. Their layout
and the meaning of the fields below were inferred from controlled observations on one band
(a night's sleep, a timed walk, a timed run, a charging cycle). Fields whose meaning is not
known are kept as ``unknown_*`` with their raw value. Treat all names as provisional.

Layout as observed:

- A packet starts with ``02``, a sequence number and two further bytes; the rest is a byte
  stream of records. Records can continue in the next packet, so packets of one transfer are
  joined in sequence order before parsing. Sequence numbers start again at 1 once the band's
  context memory has been emptied; the last packet of a transfer may still be growing and is
  delivered longer on a later read (its unwritten tail reads as ``ff`` bytes).
- A record is ``type (1 byte), length (1 byte), unix time (4 bytes, little endian)`` followed
  by ``length - 4`` bytes of 16-bit little-endian values.
- The time stamp marks the **end** of a 10-minute window.

Record types:

==========  =========================================================================
``0x80``    seconds per state, adding up to the window: charging, sleep, three activity
            levels (unknown), awake at rest
``0x81``    step counters: walking, running, a signed value of unknown meaning, a third counter
``0x82``    seconds per activity level: still (including sleep), light, moderate, intense,
            unknown; all zero while charging
``0x83``    event entries (irregular: around connections, when charging starts); kept raw
==========  =========================================================================
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

WINDOW_S = 600

# plausible unix time range for record time stamps (2020-01-01 .. 2100-01-01)
_T_MIN, _T_MAX = 1_577_836_800, 4_102_444_800
_EXPECTED_LEN = {0x80: 16, 0x81: 12, 0x82: 18}


@dataclass(frozen=True)
class ContextRecord:
    """One raw record: its type, unix time stamp and the bytes after the time stamp."""

    type: int
    t_unix: int
    data: bytes

    def values(self, signed: Iterable[int] = ()) -> list[int]:
        """The record's 16-bit little-endian values; indices in ``signed`` are read signed."""
        sig = set(signed)
        return [
            int.from_bytes(self.data[k : k + 2], "little", signed=(k // 2) in sig)
            for k in range(0, len(self.data) - 1, 2)
        ]


@dataclass
class ContextWindow:
    """Decoded values of one 10-minute window, ending at ``t_end``."""

    t_end: int
    walk_steps: int | None = None
    run_steps: int | None = None
    other_steps: int | None = None
    sleep_s: int | None = None
    rest_s: int | None = None
    charging_s: int | None = None
    still_s: int | None = None
    light_s: int | None = None
    moderate_s: int | None = None
    intense_s: int | None = None
    unknown: dict[str, int] = field(default_factory=dict)

    @property
    def steps(self) -> int | None:
        """Walking + running + other steps, as counted by the band."""
        if self.walk_steps is None:
            return None
        return self.walk_steps + (self.run_steps or 0) + (self.other_steps or 0)


def _extends(longer: bytes, shorter: bytes) -> bool:
    """True if ``longer`` is ``shorter`` written further.

    Unwritten memory reads as ``ff`` bytes, so a packet read while still being written can
    end in ``ff`` bytes that hold data when the packet is read again later.
    """
    return longer.startswith(shorter.rstrip(b"\xff"))


def assemble_streams(packets: Iterable[bytes]) -> list[bytes]:
    """Join stored context packets into contiguous byte streams.

    ``packets`` in the order they were stored (oldest transfer first). A packet seen again in
    a longer form replaces the shorter one; a packet whose sequence number was used before
    with different content starts a new period (the band's memory was emptied in between).
    Within a period, only packets with consecutive sequence numbers are joined, so a missing
    packet never glues unrelated bytes together.
    """
    periods: list[dict[int, bytes]] = []
    cur: dict[int, bytes] = {}
    for p in packets:
        if len(p) < 4 or p[0] != 0x02:
            continue
        seq = p[1]
        old = cur.get(seq)
        if old is not None and not (_extends(p, old) or _extends(old, p)):
            periods.append(cur)
            cur = {}
            old = None
        if old is None or len(p) > len(old):
            cur[seq] = p
    periods.append(cur)

    streams: list[bytes] = []
    for per in periods:
        run: list[bytes] = []
        prev = None
        for seq in sorted(per):
            if prev is not None and seq != prev + 1 and run:
                streams.append(b"".join(run))
                run = []
            run.append(per[seq][4:])
            prev = seq
        if run:
            streams.append(b"".join(run))
    return streams


def parse_records(stream: bytes) -> list[ContextRecord]:
    """Parse one byte stream into records; bytes that do not form a valid record are skipped."""
    out: list[ContextRecord] = []
    i = 0
    while i + 6 <= len(stream):
        typ, n = stream[i], stream[i + 1]
        t = int.from_bytes(stream[i + 2 : i + 6], "little")
        ok = (
            0x80 <= typ <= 0x8F
            and 4 <= n <= 0x40
            and _EXPECTED_LEN.get(typ, n) == n
            and _T_MIN <= t < _T_MAX
            and i + 2 + n <= len(stream)
        )
        if ok:
            out.append(ContextRecord(typ, t, bytes(stream[i + 6 : i + 2 + n])))
            i += 2 + n
        else:
            i += 1
    return out


def decode_packets(packets: Iterable[bytes]) -> list[ContextRecord]:
    """All distinct records in stored packets, sorted by time and type."""
    seen: dict[tuple[int, int, bytes], ContextRecord] = {}
    for s in assemble_streams(packets):
        for r in parse_records(s):
            seen.setdefault((r.type, r.t_unix, r.data), r)
    return sorted(seen.values(), key=lambda r: (r.t_unix, r.type))


def windows(records: Iterable[ContextRecord]) -> list[ContextWindow]:
    """Combine the per-window records (types 0x80-0x82) into one row per 10-minute window."""
    by_t: dict[int, ContextWindow] = {}
    for r in records:
        if r.type not in _EXPECTED_LEN:
            continue
        w = by_t.setdefault(r.t_unix, ContextWindow(r.t_unix))
        if r.type == 0x81:
            v = r.values(signed=[2])
            w.walk_steps, w.run_steps, w.other_steps = v[0], v[1], v[3]
            w.unknown["signed_2"] = v[2]
        elif r.type == 0x80:
            v = r.values()
            w.charging_s, w.sleep_s, w.rest_s = v[0], v[1], v[5]
            w.unknown.update(state_2=v[2], state_3=v[3], state_4=v[4])
        elif r.type == 0x82:
            v = r.values()
            w.still_s, w.light_s, w.moderate_s, w.intense_s = v[0], v[1], v[2], v[3]
            w.unknown.update(level_4=v[4], level_5=v[5], level_6=v[6])
    return [by_t[t] for t in sorted(by_t)]
