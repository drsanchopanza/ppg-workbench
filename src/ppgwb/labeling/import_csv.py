"""Import reference values (e.g. blood pressure) from a CSV file.

Any source works: an export from an app or a health platform, a measurement diary, another
device. One row per value. A row is either

- a **point value** with one time (``time``), e.g. a single cuff reading, or
- an **interval value** with ``start`` and ``end``, e.g. an average over a period as some apps
  export. Interval values are stored but never paired with a single recording; they can still
  serve as a personal baseline (offset).

Default column names (case-insensitive): ``time``, ``start``, ``end``, ``sys``, ``dia``,
``map``, ``hr``, ``tag``, ``source``. Other names can be mapped, e.g. ``{"time": "Datum"}``.
Times are ISO 8601 (``2026-12-13 08:15``, ``2026-12-13T08:15:00+01:00``) or unix seconds;
times without a zone are read as local time.
"""

from __future__ import annotations

import csv
import math
from datetime import datetime
from pathlib import Path
from typing import Any

from ppgwb.devices.base import ReferenceValue

VALUE_KEYS = ("sys", "dia", "map", "hr")
FIELDS = ("time", "start", "end", *VALUE_KEYS, "tag", "source")
DEFAULT_DEVICE = "reference"


def parse_time(text: str) -> float:
    """ISO 8601 or unix seconds -> unix seconds. Naive times are local time."""
    s = text.strip()
    try:
        return float(s)
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError as e:
        raise ValueError(f"cannot read time {text!r} (use ISO 8601 or unix seconds)") from e


def _number(text: str | None) -> float | None:
    if text is None or not text.strip():
        return None
    v = float(text.strip().replace(",", "."))
    return None if math.isnan(v) else v


def read_reference_csv(
    path: str | Path,
    *,
    device: str = DEFAULT_DEVICE,
    columns: dict[str, str] | None = None,
    delimiter: str | None = None,
) -> list[ReferenceValue]:
    """Read a CSV of reference values. ``columns`` maps our field names to the file's headers."""
    text = Path(path).read_text(encoding="utf-8-sig")
    if delimiter is None:
        try:
            delimiter = csv.Sniffer().sniff(text.splitlines()[0], delimiters=",;\t").delimiter
        except (csv.Error, IndexError):
            delimiter = ","
    rows = list(csv.DictReader(text.splitlines(), delimiter=delimiter))
    if not rows:
        return []
    header = {h.strip().lower(): h for h in rows[0] if h is not None}
    wanted = {f: (columns or {}).get(f, f).strip().lower() for f in FIELDS}
    unknown = [f"{f}={c}" for f, c in (columns or {}).items() if c.strip().lower() not in header]
    if unknown:
        raise ValueError(f"column(s) not in the file: {', '.join(unknown)}; found {list(header)}")
    col = {f: header[c] for f, c in wanted.items() if c in header}
    if "time" not in col and not ("start" in col and "end" in col):
        raise ValueError(f"need a 'time' column or 'start' and 'end' columns; found {list(header)}")
    if not any(k in col for k in VALUE_KEYS):
        raise ValueError(f"need at least one value column of {VALUE_KEYS}; found {list(header)}")

    out: list[ReferenceValue] = []
    for line, row in enumerate(rows, start=2):
        try:
            values = {k: v for k in VALUE_KEYS if k in col and (v := _number(row[col[k]]))}
            if not values:
                continue
            meta: dict[str, Any] = {"ok": True, "imported_from": Path(path).name}
            for k in ("tag", "source"):
                if k in col and row[col[k]] and row[col[k]].strip():
                    meta[k] = row[col[k]].strip()
            t_point = row.get(col["time"], "") if "time" in col else ""
            if t_point and t_point.strip():
                t = parse_time(t_point)
                meta["kind"] = "point"
            else:
                t0, t1 = parse_time(row[col["start"]]), parse_time(row[col["end"]])
                if t1 < t0:
                    raise ValueError("end before start")
                t = (t0 + t1) / 2
                meta.update(kind="interval", t_start=t0, t_end=t1)
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"{Path(path).name}, line {line}: {e}") from e
        out.append(ReferenceValue(device=device, t_unix=t, values=values, meta=meta))
    return out


def is_interval(ref: ReferenceValue) -> bool:
    """True for values averaged over a period; they are not paired with single recordings."""
    return ref.meta.get("kind") == "interval"


def write_reference_csv(path: str | Path, refs: list[ReferenceValue]) -> Path:
    """Write reference values in the format :func:`read_reference_csv` reads (point values)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = [k for k in VALUE_KEYS if any(k in r.values for r in refs)]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time", *keys, "tag"])
        for r in sorted(refs, key=lambda r: r.t_unix):
            when = datetime.fromtimestamp(r.t_unix).astimezone().isoformat(timespec="seconds")
            w.writerow([when, *(_fmt(r.values.get(k)) for k in keys), r.meta.get("tag") or ""])
    return path


def _fmt(v: float | None) -> str:
    if v is None or math.isnan(v):
        return ""
    return str(int(v)) if float(v).is_integer() else f"{v:g}"
