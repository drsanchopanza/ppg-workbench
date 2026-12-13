"""SQLite store for :class:`~ppgwb.devices.base.RawRecording` (device-independent).

One row per recording, samples as int32 little-endian blob of shape (n_channels, n_samples).
Re-reading the same recording is idempotent; a complete recording replaces an incomplete one
with the same id.
"""

from __future__ import annotations

import builtins
import json
import os
import sqlite3
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from ppgwb.devices.base import RawRecording, ReferenceValue

SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_recording (
    record_id     TEXT PRIMARY KEY,
    device        TEXT    NOT NULL,
    t0_unix       REAL    NOT NULL,
    fs            REAL    NOT NULL,
    n_channels    INTEGER NOT NULL,
    n_samples     INTEGER NOT NULL,
    samples       BLOB    NOT NULL,      -- int32 little-endian, (n_channels, n_samples)
    channel_names TEXT    NOT NULL,      -- JSON list
    complete      INTEGER NOT NULL,
    meta          TEXT    NOT NULL,      -- JSON
    fetched_at    REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS raw_recording_t0 ON raw_recording (device, t0_unix);
CREATE TABLE IF NOT EXISTS reference_value (
    ref_id    TEXT PRIMARY KEY,           -- device:t_unix
    device    TEXT    NOT NULL,
    t_unix    REAL    NOT NULL,
    values_   TEXT    NOT NULL,           -- JSON {name: value}
    ok        INTEGER NOT NULL,
    meta      TEXT    NOT NULL,           -- JSON
    added_at  REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS reference_value_t ON reference_value (device, t_unix);
CREATE TABLE IF NOT EXISTS context_packet (
    packet_id  TEXT PRIMARY KEY,         -- device:sha256(payload):occurrence within a transfer
    device     TEXT    NOT NULL,
    payload    BLOB    NOT NULL,         -- raw, undecoded
    position   INTEGER NOT NULL,         -- index within the transfer it was first seen in
    fetched_at REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS context_packet_t ON context_packet (device, fetched_at, position);
CREATE TABLE IF NOT EXISTS device_status (
    at          REAL    NOT NULL,         -- unix time the status was read
    device      TEXT    NOT NULL,
    battery_pct INTEGER,                  -- NULL if the device did not report it
    info        TEXT    NOT NULL,         -- JSON, e.g. {"firmware": ...}
    PRIMARY KEY (device, at)
);
CREATE TABLE IF NOT EXISTS read_log (
    at      REAL PRIMARY KEY,
    device  TEXT NOT NULL,
    n_read  INTEGER NOT NULL,
    n_new   INTEGER NOT NULL,
    info    TEXT                         -- JSON
);
"""


def default_db_path() -> Path:
    env = os.environ.get("PPGWB_DB")
    if env:
        return Path(env).expanduser()
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "ppgwb" / "ppgwb.sqlite"


def _json_default(o: Any):
    if isinstance(o, bytes):
        return o.hex()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


class RawStore:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else default_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> RawStore:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def add(self, recs: list[RawRecording]) -> int:
        """Insert recordings; returns the number of new or upgraded (now complete) rows."""
        now, new = time.time(), 0
        for r in recs:
            if not r.record_id:
                raise ValueError("recording without record_id cannot be stored")
            s = np.atleast_2d(np.asarray(r.samples)).astype("<i4")
            cur = self.db.execute(
                """INSERT INTO raw_recording VALUES (?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(record_id) DO UPDATE SET samples=excluded.samples,
                     n_samples=excluded.n_samples, complete=excluded.complete,
                     meta=excluded.meta, fetched_at=excluded.fetched_at
                   WHERE raw_recording.complete = 0 AND excluded.complete = 1""",
                (
                    r.record_id,
                    r.device,
                    r.t0_unix,
                    r.fs,
                    s.shape[0],
                    s.shape[1],
                    s.tobytes(),
                    json.dumps(r.channel_names),
                    int(bool(r.meta.get("complete", True))),
                    json.dumps(r.meta, default=_json_default),
                    now,
                ),
            )
            new += max(cur.rowcount, 0)
        self.db.commit()
        return new

    def add_context(self, device: str, packets: list[bytes]) -> int:
        """Store raw context packets of one transfer; returns the number of new ones.

        A device delivers the same packets on every read until they are removed from it, so
        packets are deduplicated by content. Identical packets within one transfer are kept
        apart by their occurrence count, so genuine repeats are not lost.
        """
        import hashlib

        now, new = time.time(), 0
        seen: dict[str, int] = {}
        for pos, p in enumerate(packets):
            h = hashlib.sha256(p).hexdigest()
            seen[h] = seen.get(h, 0) + 1
            cur = self.db.execute(
                "INSERT OR IGNORE INTO context_packet VALUES (?,?,?,?,?)",
                (f"{device}:{h}:{seen[h]}", device, bytes(p), pos, now),
            )
            new += max(cur.rowcount, 0)
        self.db.commit()
        return new

    def context_packets(self, device: str | None = None) -> list[dict[str, Any]]:
        """All stored context packets, oldest transfer first."""
        q = "SELECT device, payload, position, fetched_at FROM context_packet"
        args: tuple = ()
        if device:
            q, args = q + " WHERE device = ?", (device,)
        rows = self.db.execute(q + " ORDER BY fetched_at, position", args).fetchall()
        return [
            {"device": d, "payload": bytes(b), "position": i, "fetched_at": t}
            for d, b, i, t in rows
        ]

    def add_status(self, device: str, info: dict[str, Any], at: float | None = None) -> None:
        """Record a device status read (battery level, firmware) at connection time."""
        battery = info.get("battery_pct")
        extra = {k: v for k, v in info.items() if k == "firmware" and v}
        self.db.execute(
            "INSERT OR REPLACE INTO device_status VALUES (?,?,?,?)",
            (
                time.time() if at is None else at,
                device,
                None if battery is None else int(battery),
                json.dumps(extra, default=_json_default),
            ),
        )
        self.db.commit()

    def status_history(
        self, device: str | None = None, since_unix: float | None = None
    ) -> builtins.list[dict[str, Any]]:
        """Stored status reads, oldest first."""
        q = "SELECT at, device, battery_pct, info FROM device_status WHERE 1=1"
        args: builtins.list[Any] = []
        if device:
            q += " AND device = ?"
            args.append(device)
        if since_unix is not None:
            q += " AND at >= ?"
            args.append(since_unix)
        rows = self.db.execute(q + " ORDER BY at", args).fetchall()
        return [{"at": a, "device": d, "battery_pct": b, **json.loads(i)} for a, d, b, i in rows]

    def log_read(self, device: str, n_read: int, n_new: int, info: dict | None = None) -> None:
        self.db.execute(
            "INSERT INTO read_log VALUES (?,?,?,?,?)",
            (time.time(), device, n_read, n_new, json.dumps(info or {}, default=_json_default)),
        )
        self.db.commit()

    def get(self, record_id: str) -> RawRecording:
        row = self.db.execute(
            "SELECT record_id, device, t0_unix, fs, n_channels, n_samples, samples, "
            "channel_names, meta FROM raw_recording WHERE record_id = ?",
            (record_id,),
        ).fetchone()
        if row is None:
            raise KeyError(record_id)
        return self._row_to_raw(row)

    def list(self, device: str | None = None, limit: int = 20) -> builtins.list[dict[str, Any]]:
        q = (
            "SELECT record_id, device, t0_unix, fs, n_channels, n_samples, complete "
            "FROM raw_recording"
        )
        args: tuple = ()
        if device:
            q, args = q + " WHERE device = ?", (device,)
        q += " ORDER BY t0_unix DESC LIMIT ?"
        cols = ["record_id", "device", "t0_unix", "fs", "n_channels", "n_samples", "complete"]
        return [dict(zip(cols, r, strict=True)) for r in self.db.execute(q, (*args, limit))]

    def count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM raw_recording").fetchone()[0]

    def iter(self, device: str | None = None) -> Iterator[RawRecording]:
        q = (
            "SELECT record_id, device, t0_unix, fs, n_channels, n_samples, samples, "
            "channel_names, meta FROM raw_recording"
        )
        args: tuple = ()
        if device:
            q, args = q + " WHERE device = ?", (device,)
        for row in self.db.execute(q + " ORDER BY t0_unix", args):
            yield self._row_to_raw(row)

    def add_references(self, refs: builtins.list[ReferenceValue]) -> int:
        """Insert reference values (e.g. cuff measurements). Idempotent by device + time."""
        now, new = time.time(), 0
        for r in refs:
            ref_id = f"{r.device}:{round(r.t_unix)}"
            cur = self.db.execute(
                "INSERT OR IGNORE INTO reference_value VALUES (?,?,?,?,?,?,?)",
                (
                    ref_id,
                    r.device,
                    r.t_unix,
                    json.dumps(r.values),
                    int(bool(r.meta.get("ok", True))),
                    json.dumps(r.meta, default=_json_default),
                    now,
                ),
            )
            new += max(cur.rowcount, 0)
        self.db.commit()
        return new

    def list_references(
        self, device: str | None = None, limit: int = 20
    ) -> builtins.list[dict[str, Any]]:
        q = "SELECT ref_id, device, t_unix, values_, ok, meta FROM reference_value"
        args: tuple = ()
        if device:
            q, args = q + " WHERE device = ?", (device,)
        q += " ORDER BY t_unix DESC LIMIT ?"
        cols = ["ref_id", "device", "t_unix", "values", "ok", "meta"]
        out = []
        for r in self.db.execute(q, (*args, limit)):
            d = dict(zip(cols, r, strict=True))
            d["values"] = json.loads(d["values"])
            d["meta"] = json.loads(d["meta"]) if d["meta"] else {}
            out.append(d)
        return out

    @staticmethod
    def _row_to_raw(row) -> RawRecording:
        rid, device, t0, fs, nch, ns, blob, names, meta = row
        samples = np.frombuffer(blob, dtype="<i4").reshape(nch, ns).astype(np.int32)
        return RawRecording(
            device=device,
            t0_unix=t0,
            fs=fs,
            samples=samples if nch > 1 else samples[0],
            channel_names=json.loads(names),
            record_id=rid,
            meta=json.loads(meta),
        )
