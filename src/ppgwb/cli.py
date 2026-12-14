"""Command line interface: ``ppgwb <command>``."""

from __future__ import annotations

import argparse
import asyncio
import csv
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from ppgwb import DISCLAIMER_SHORT, __version__


def _log(msg: str) -> None:
    print(f"  {msg}", file=sys.stderr)


def _store(args):
    from ppgwb.config import load_config
    from ppgwb.io import RawStore

    # precedence: --db, then the PPGWB_DB environment variable, then the config file
    db = args.db or os.environ.get("PPGWB_DB") or load_config().get("db")
    return RawStore(Path(db).expanduser() if db else None)


def _cmd_devices(_: argparse.Namespace) -> int:
    from ppgwb.devices import available

    for name, cls in available().items():
        print(f"{name:12s} [{cls.kind}]  {cls.description}")
    return 0


_SCAN_HINT = (
    "is it in range and advertising? Switch off Bluetooth on the phone (the band only "
    "advertises while not connected to it); switch the cuff on."
)


def _cmd_scan(args: argparse.Namespace) -> int:
    from ppgwb.devices.scan import scan

    print(f"scanning {args.timeout:.0f} s for supported devices (passive, no connection) ...")
    try:
        found = asyncio.run(scan(args.timeout, args.device))
    except ImportError:
        print("error: scanning needs the BLE extra: pip install -e '.[ble]'", file=sys.stderr)
        return 2
    if not found:
        print(f"nothing found - {_SCAN_HINT}", file=sys.stderr)
        return 1
    print(f"\n{'device':12s} {'address':19s} {'rssi':>5s}  name")
    for f in found:
        print(f"{f.device:12s} {f.address:19s} {f.rssi if f.rssi is not None else '':>5}  {f.name}")
    first: dict[str, Any] = {}
    for f in found:
        first.setdefault(f.device, f)
    print("\nPut the address into ~/.config/ppgwb/config.toml (keep that file private):")
    for dev, f in first.items():
        print(f'  [devices.{dev}]\n  address = "{f.address}"')
    print("The advertised name can contain a device identifier: don't post it publicly.")
    return 0


def _cmd_pair(args: argparse.Namespace) -> int:
    from ppgwb.config import device_options, load_config
    from ppgwb.devices import get

    reader = get(args.device)()
    if not hasattr(reader, "pair"):
        print(f"error: {args.device} does not support pairing", file=sys.stderr)
        return 2
    address = args.address or device_options(load_config(), args.device).get("address")
    if not address:
        from ppgwb.devices.scan import scan

        print(f"no address given - scanning 15 s for a {args.device} ...")
        found = asyncio.run(scan(15.0, args.device))
        if len(found) != 1:
            print(
                f"error: found {len(found)} {args.device} device(s); "
                + ("pass --address (see 'ppgwb scan')" if found else _SCAN_HINT),
                file=sys.stderr,
            )
            return 2
        address = found[0].address
        print(f"found {args.device} at {address}")
    try:
        info = asyncio.run(reader.pair(address, args.account, log=_log))
    except (RuntimeError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(
        f"paired. firmware {info.get('firmware')}, battery {info.get('battery_pct')} %, "
        f"{info.get('frames_pending')} recordings pending"
    )
    return 0


_DELETE_WARNING = """\
--delete-after-read: once the recordings are verifiably stored here, they are DELETED from the
band. Use this only if you do NOT use the official Hilo app: deleted recordings never reach the
app or the Hilo cloud, so you get no Hilo values for them. This cannot be undone.
Experimental - see docs/devices/hilo_band.md."""


def _store_and_verify(store, recs, stored: dict) -> bool:
    """Store recordings and read each one back; True only if every one matches exactly."""
    import numpy as np

    if not recs:
        return False
    stored["new"] += store.add(recs)
    for r in recs:
        try:
            got = store.get(r.record_id)
        except KeyError:
            return False
        if not np.array_equal(np.atleast_2d(got.samples), np.atleast_2d(np.asarray(r.samples))):
            return False
    return True


def _select_recordings(store, args) -> list:
    """Recordings for a report: explicit ids, a local time range, or the latest N."""
    if getattr(args, "with_reference", False) and not args.id:
        from ppgwb.report.sections.predictions import paired_reference

        lo = datetime.fromisoformat(args.time_from).timestamp() if args.time_from else -1e18
        hi = datetime.fromisoformat(args.time_to).timestamp() if args.time_to else 1e18
        recs = [
            r
            for r in store.iter(args.device)
            if lo <= r.t0_unix <= hi
            and paired_reference(store, r, args.reference_device) is not None
        ]
        return sorted(recs, key=lambda r: r.t0_unix)[-args.last :]
    if args.id:
        return [store.get(i) for i in args.id]
    if args.time_from or args.time_to:
        lo = datetime.fromisoformat(args.time_from).timestamp() if args.time_from else -1e18
        hi = datetime.fromisoformat(args.time_to).timestamp() if args.time_to else 1e18
        return [r for r in store.iter(args.device) if lo <= r.t0_unix <= hi]
    rows = store.list(args.device, limit=args.last)
    return [store.get(r["record_id"]) for r in reversed(rows)]


def _cmd_report(args: argparse.Namespace) -> int:
    try:
        from ppgwb.report import DEFAULT_SECTIONS, build_report
    except ImportError as e:
        print(f"error: reports need matplotlib ({e}); pip install -e '.[ml]'", file=sys.stderr)
        return 1
    sections = args.sections.split(",") if args.sections else list(DEFAULT_SECTIONS)
    model_set = None
    if args.models:
        from ppgwb.models.fitted import FittedModelSet

        model_set = FittedModelSet.load(args.models)
    with _store(args) as store:
        try:
            per_recording = {"recordings", "predictions", "models"} & set(sections)
            recs = _select_recordings(store, args) if per_recording else []
        except KeyError as e:
            print(f"error: unknown recording id {e}", file=sys.stderr)
            return 1
        try:
            window = None
            if args.calib_window:
                lo, hi = (datetime.fromisoformat(v).timestamp() for v in args.calib_window)
                window = (lo, hi)
            path = build_report(
                args.out,
                store=store,
                sections=sections,
                recordings=recs,
                channel=args.channel,
                exclude_tags=args.exclude_tag or (),
                prior=not args.no_prior,
                calib_window=window,
                finetune_alpha=args.finetune_alpha,
                model_set=model_set,
                reference_device=args.reference_device,
            )
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    print(f"report written: {path} (sections: {', '.join(sections)}; {len(recs)} recording(s))")
    return 0


def _cmd_read(args: argparse.Namespace) -> int:
    from ppgwb.config import device_options, load_config
    from ppgwb.devices import get

    reader = get(args.device)()
    opts = device_options(load_config(), args.device)
    for key in ("address", "mode", "part", "count", "pause"):
        if getattr(args, key) is not None:
            opts[key] = getattr(args, key)
    opts["log"] = _log
    if args.delete_after_read:
        print(_DELETE_WARNING)
        if not args.yes and input("Type 'delete' to continue: ").strip() != "delete":
            print("aborted - nothing read, nothing deleted")
            return 1
    with _store(args) as store:
        stored = {"new": 0}
        ctx: dict[str, Any] = {}
        if args.context:
            opts["context_sink"] = lambda res: ctx.update(
                res=res, new=store.add_context(args.device, res.packets)
            )
        opts["status_sink"] = store.add_status
        if args.delete_after_read:
            opts["delete_after_read"] = True
            opts["commit"] = lambda recs: _store_and_verify(store, recs, stored)
        try:
            recs = asyncio.run(reader.read(**opts))
        except (RuntimeError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        new = stored["new"] + store.add(recs)  # idempotent if already stored above
        store.log_read(
            args.device,
            len(recs),
            new,
            {"mode": opts.get("mode"), "delete_after_read": args.delete_after_read},
        )
        incomplete = sum(not r.meta.get("complete", True) for r in recs)
        print(f"{len(recs)} recordings read, {new} new, {incomplete} incomplete -> {store.path}")
        if "res" in ctx:
            r = ctx["res"]
            print(
                f"{len(r.packets)} context packets read, {ctx['new']} new"
                f"{'' if r.complete else ' (count differs from the announcement)'}"
            )
    if recs:
        t = sorted(float(getattr(r, "t0_unix", getattr(r, "t_unix", 0.0))) for r in recs)
        print(
            f"period: {datetime.fromtimestamp(t[0]):%Y-%m-%d %H:%M} - "
            f"{datetime.fromtimestamp(t[-1]):%Y-%m-%d %H:%M} (local time)"
        )
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from ppgwb.devices.base import ReferenceValue
    from ppgwb.labeling import pair_by_time
    from ppgwb.models.dataset import FeatureDataset
    from ppgwb.models.train import cross_validate

    with _store(args) as store:
        records = list(store.iter(args.ppg_device))
        references = [
            ReferenceValue(
                device=r["device"], t_unix=r["t_unix"], values=r["values"], meta=r.get("meta", {})
            )
            for r in store.list_references(args.reference_device, limit=100000)
        ]
    if args.exclude_tag:
        drop = set(args.exclude_tag)
        kept = [r for r in references if r.meta.get("tag") not in drop]
        n_dropped = len(references) - len(kept)
        references = kept
        if n_dropped:
            print(
                f"excluded {n_dropped} reference(s) tagged {', '.join(sorted(drop))} "
                "(held out, e.g. for 'ppgwb assess')"
            )
    note = ""
    if args.calib:
        from ppgwb.labeling import personal_offset, split_calibration, subtract_offset

        if args.calib_window:
            try:
                lo = datetime.fromisoformat(args.calib_window[0]).timestamp()
                hi = datetime.fromisoformat(args.calib_window[1]).timestamp()
            except ValueError as e:
                print(
                    f"error: --calib-window needs two local times like '2026-12-10 07:00' ({e})",
                    file=sys.stderr,
                )
                return 1
            try:
                cal, trend = split_calibration(references, window=(lo, hi))
            except ValueError as e:
                print(f"error: --calib-window: {e}", file=sys.stderr)
                return 1
            offset = personal_offset(cal)
            anchor = f"{len(cal)} cuff readings in resting window"
        else:
            if len(references) <= args.calib_n:
                print(
                    f"error: --calib needs more than {args.calib_n} reference values "
                    f"(have {len(references)}): some anchor the baseline, the rest are the trend",
                    file=sys.stderr,
                )
                return 1
            cal, trend = split_calibration(references, n_cal=args.calib_n)
            offset = personal_offset(cal)
            anchor = f"earliest {args.calib_n}"
        references = subtract_offset(trend, offset)  # predict the residual over the baseline
        shown = ", ".join(f"{k} {v:.0f}" for k, v in offset.items())
        note = f" (residual over cuff baseline [{shown}] from {anchor})"
    if args.base and not args.calib:
        print(
            "error: --base fine-tunes a residual prior, so it needs --calib "
            "(the base predicts a deviation over your personal cuff baseline)",
            file=sys.stderr,
        )
        return 1
    pairs = pair_by_time(records, references, tol_s=args.tol)
    if not pairs:
        print(
            "error: no recording/reference pairs found (collect a paired session first)",
            file=sys.stderr,
        )
        return 1
    ds_full = FeatureDataset.from_pairs(pairs, target=args.target)
    if note:
        print(note.strip())
    print(
        f"{len(ds_full)} pairs, {len(ds_full.feature_names)} features, "
        f"target '{ds_full.target_name}' (mean {ds_full.y.mean():.1f}, sd {ds_full.y.std():.1f})"
    )

    if args.base:
        from ppgwb.models import RidgeBaseModel
        from ppgwb.models.portable import FineTuneRidge, default_base_path
        from ppgwb.models.validation import blocked_cv_predict, evaluate

        base_path = default_base_path(args.target) if args.base == "default" else Path(args.base)
        if not base_path.exists():
            print(
                f"error: base artifact not found: {base_path}"
                + (" (no base ships for this build)" if args.base == "default" else ""),
                file=sys.stderr,
            )
            return 1
        base = RidgeBaseModel.load(base_path)
        if base.target != args.target:
            print(
                f"error: base is for target '{base.target}', not '{args.target}'", file=sys.stderr
            )
            return 1
        if list(base.feature_names) != list(ds_full.feature_names):
            print("error: base feature set does not match this build's features", file=sys.stderr)
            return 1
        base_only = evaluate(base.predict(ds_full.X), ds_full.y)
        ft = evaluate(
            blocked_cv_predict(
                FineTuneRidge(base, args.finetune_alpha),
                ds_full.X,
                ds_full.y,
                ds_full.t,
                args.blocks,
            ),
            ds_full.y,
        )
        prov = (base.meta or {}).get("note", "pretrained prior")
        print(f"\nbase: {args.base}  ({prov})")
        print(f"{'model':22s} {'MAE':>7s} {'r':>6s} {'varR':>6s}")
        print(
            f"{'base (prior, no fit)':22s} {base_only['mae']:7.2f} {base_only['r']:6.2f} "
            f"{base_only['var_ratio']:6.2f}"
        )
        print(
            f"{f'finetuned(a={args.finetune_alpha:g})':22s} {ft['mae']:7.2f} {ft['r']:6.2f} "
            f"{ft['var_ratio']:6.2f}"
        )
        print("  (lower finetune alpha adapts more to your data; higher trusts the base)")

    ds = ds_full.drop_constant()
    print(f"\nfrom scratch (A), {len(ds.feature_names)} features:")
    results = cross_validate(ds, n_blocks=args.blocks, loo=args.loo, include_mlp=args.mlp)
    print(
        f"\n{'model':16s} {'blocks MAE':>11s} {'r':>6s} {'varR':>6s}"
        + ("   {:>11s} {:>6s}".format("LOO MAE", "r") if args.loo else "")
    )
    for name, res in results.items():
        b = res["blocks"]
        line = f"{name:16s} {b['mae']:11.2f} {b['r']:6.2f} {b['var_ratio']:6.2f}"
        if args.loo:
            line += f"   {res['loo']['mae']:11.2f} {res['loo']['r']:6.2f}"
        print(line)
    print("\nvarR = var(prediction)/var(target); near 0 = flat prediction.")
    print("Method comparison on your own data, not a clinical validation.")
    return 0


def _cmd_session(args: argparse.Namespace) -> int:
    from ppgwb.config import device_options, load_config
    from ppgwb.recording import paired_session

    cfg = load_config()
    band_addr = args.band_address or device_options(cfg, "hilo_band").get("address")
    cuff_addr = args.cuff_address or device_options(cfg, "hilo_cuff").get("address")
    if not band_addr:
        print("error: band address required (--band-address or config)", file=sys.stderr)
        return 2
    if not args.yes:
        ans = input(
            f"Run {args.count} paired band+cuff measurement(s)? This inflates the "
            "cuff. Band on one wrist, cuff on the OTHER upper arm. [y/N]: "
        )
        if ans.strip().lower() not in ("y", "yes"):
            print("cancelled")
            return 0
    try:
        res = asyncio.run(
            paired_session(
                band_addr,
                count=args.count,
                pause=args.pause,
                log=_log,
                cuff_address=cuff_addr,
                tag=args.tag,
            )
        )
    except (RuntimeError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    with _store(args) as store:
        n_rec = store.add(res.recordings)
        n_ref = store.add_references(res.references)
        for device, info in res.status.items():
            store.add_status(device, info)
    print(
        f"{len(res.recordings)} recordings ({n_rec} new), "
        f"{len(res.references)} reference values ({n_ref} new) -> stored"
    )
    print("Check readiness with:  ppgwb coverage")
    return 0


def _cmd_battery(args: argparse.Namespace) -> int:
    since = None
    if args.days is not None:
        since = datetime.now().timestamp() - args.days * 86400
    with _store(args) as store:
        rows = store.status_history(args.device, since)
    if not rows:
        print("no battery readings stored yet - they are recorded on every read or session")
        return 0
    last: dict[str, tuple[float, int]] = {}
    print(f"{'time':16s}  {'device':10s}  battery  change/day")
    for r in rows:
        pct = r["battery_pct"]
        rate = ""
        prev = last.get(r["device"])
        if pct is not None and prev is not None and r["at"] - prev[0] > 3600 and pct <= prev[1]:
            rate = f"{(pct - prev[1]) / ((r['at'] - prev[0]) / 86400):+.0f} %"
        when = datetime.fromtimestamp(r["at"]).strftime("%Y-%m-%d %H:%M")
        shown = "  -" if pct is None else f"{pct:3d} %"
        print(f"{when:16s}  {r['device']:10s}  {shown:>7s}  {rate}")
        if pct is not None:
            last[r["device"]] = (r["at"], pct)
    return 0


def _cmd_context(args: argparse.Namespace) -> int:
    import csv

    from ppgwb.devices.hilo_band.context import decode_packets, windows
    from ppgwb.labeling.import_csv import parse_time

    with _store(args) as store:
        packets = [p["payload"] for p in store.context_packets(args.device)]
    rows = windows(decode_packets(packets))
    t0 = parse_time(args.time_from) if args.time_from else None
    t1 = parse_time(args.time_to) if args.time_to else None
    rows = [w for w in rows if (t0 is None or w.t_end > t0) and (t1 is None or w.t_end <= t1)]
    if not rows:
        print(
            "no context data stored for this period - read it with 'ppgwb read hilo_band --context'"
        )
        return 0

    def local(t: float, fmt: str = "%Y-%m-%d %H:%M") -> str:
        return datetime.fromtimestamp(t).strftime(fmt)

    cols = [
        "walk_steps",
        "run_steps",
        "other_steps",
        "sleep_s",
        "still_s",
        "light_s",
        "moderate_s",
        "intense_s",
        "rest_s",
        "charging_s",
    ]
    if args.csv:
        unknown = sorted({k for w in rows for k in w.unknown})
        with open(args.csv, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["window_end", *cols, *(f"unknown_{k}" for k in unknown)])
            for w in rows:
                wr.writerow(
                    [datetime.fromtimestamp(w.t_end).astimezone().isoformat()]
                    + ["" if getattr(w, c) is None else getattr(w, c) for c in cols]
                    + [w.unknown.get(k, "") for k in unknown]
                )
        print(f"{len(rows)} windows -> {args.csv}")
        return 0

    def show(v: int | None) -> str:
        return "-" if v is None else str(v)

    if args.daily:
        days: dict[str, list] = {}
        for w in rows:
            days.setdefault(local(w.t_end - 1, "%Y-%m-%d"), []).append(w)
        print(
            f"{'day':10s}  windows  {'walk':>6s}  {'run':>6s}  {'other':>5s}  {'steps':>6s}"
            f"  {'sleep h':>7s}  {'intense min':>11s}  {'charging h':>10s}"
        )
        for d, ws in days.items():
            tot = {c: sum(getattr(w, c) or 0 for w in ws) for c in cols}
            steps = tot["walk_steps"] + tot["run_steps"] + tot["other_steps"]
            print(
                f"{d:10s}  {len(ws):7d}  {tot['walk_steps']:6d}  {tot['run_steps']:6d}"
                f"  {tot['other_steps']:5d}  {steps:6d}  {tot['sleep_s'] / 3600:7.1f}"
                f"  {tot['intense_s'] / 60:11.0f}  {tot['charging_s'] / 3600:10.1f}"
            )
        print(
            "# sums of the band's raw counters; windows missing from the band are not counted, "
            "and other software may count differently (e.g. while running)"
        )
        return 0

    print(
        f"{'window end':16s}  {'walk':>5s}  {'run':>5s}  {'other':>5s}  {'sleep':>5s}"
        f"  {'still':>5s}  {'light':>5s}  {'mod':>5s}  {'int':>5s}  {'rest':>5s}  {'chg':>5s}"
    )
    prev = None
    for w in rows:
        if prev is not None and w.t_end - prev > 600 + 60:
            n_missing = round((w.t_end - prev) / 600) - 1
            if n_missing >= 1:
                print(f"{'':16s}  ... {n_missing} window(s) missing")
            else:
                print(f"{'':16s}  ... window grid shifted (e.g. charging started)")
        print(
            f"{local(w.t_end):16s}  "
            + "  ".join(f"{show(getattr(w, c)):>5s}" for c in cols[:3])
            + "  "
            + "  ".join(f"{show(getattr(w, c)):>5s}" for c in cols[3:])
        )
        prev = w.t_end
    print(
        "# steps per window; other columns = seconds of the 600 s window "
        "(still includes sleep; rest = awake at rest; chg = charging). EXPERIMENTAL"
    )
    return 0


def _cmd_import_references(args: argparse.Namespace) -> int:
    from ppgwb.labeling import read_reference_csv

    columns = {}
    for m in args.map or []:
        field, _, name = m.partition("=")
        if not name:
            print(f"error: --map expects FIELD=COLUMN, got {m!r}", file=sys.stderr)
            return 2
        columns[field.strip()] = name
    try:
        refs = read_reference_csv(
            args.file, device=args.device, columns=columns, delimiter=args.delimiter
        )
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.tag:
        for r in refs:
            r.meta.setdefault("tag", args.tag)
    n_int = sum(r.meta.get("kind") == "interval" for r in refs)
    if refs:
        t = sorted(r.t_unix for r in refs)
        print(
            f"{len(refs)} values ({len(refs) - n_int} point, {n_int} interval), "
            f"{datetime.fromtimestamp(t[0]):%Y-%m-%d %H:%M} - "
            f"{datetime.fromtimestamp(t[-1]):%Y-%m-%d %H:%M}, as device '{args.device}'"
        )
    else:
        print("no values found")
    if args.dry_run or not refs:
        return 0
    with _store(args) as store:
        new = store.add_references(refs)
    print(f"{new} new -> {store.path}")
    print(f"use them with --reference-device {args.device} (train, assess, coverage, report)")
    return 0


def _cmd_coverage(args: argparse.Namespace) -> int:
    from ppgwb.devices.base import ReferenceValue
    from ppgwb.recording import coverage

    with _store(args) as store:
        records = list(store.iter(args.ppg_device))
        references = [
            ReferenceValue(
                device=r["device"], t_unix=r["t_unix"], values=r["values"], meta=r.get("meta", {})
            )
            for r in store.list_references(args.reference_device, limit=100000)
        ]
    if not records or not references:
        print("no band recordings and/or cuff references stored yet (run 'ppgwb session')")
        return 1
    cov = coverage(records, references, target=args.target, tol_s=args.tol)
    rng = (
        f"{cov.target_min:.0f}-{cov.target_max:.0f} mmHg (sd {cov.target_sd:.1f})"
        if cov.target_sd is not None
        else "n/a"
    )
    qmed = f"{cov.quality_median:.2f}" if cov.quality_median is not None else "n/a"
    print(
        f"usable pairs: {cov.n_usable} of {cov.n_pairs}  "
        f"(excluded: {cov.n_low_quality} low-quality, {cov.n_failed_cuff} failed/incomplete)"
    )
    print(f"{cov.target} spread: {rng}")
    print(f"band quality (template match), median: {qmed}")
    print(f"span: {cov.span_days:.1f} day(s) over {cov.n_days} distinct day(s)")
    print("\nreadiness:")
    for note in cov.verdict():
        print(f"  - {note}")
    return 0


def _cmd_assess(args: argparse.Namespace) -> int:
    from ppgwb.devices.base import ReferenceValue
    from ppgwb.recording import assess

    with _store(args) as store:
        records = list(store.iter(args.ppg_device))
        references = [
            ReferenceValue(
                device=r["device"], t_unix=r["t_unix"], values=r["values"], meta=r.get("meta", {})
            )
            for r in store.list_references(args.reference_device, limit=100000)
        ]
    base = None
    if args.base:
        from ppgwb.models import RidgeBaseModel
        from ppgwb.models.portable import default_base_path

        base_path = default_base_path(args.target) if args.base == "default" else Path(args.base)
        if not base_path.exists():
            print(f"error: base artifact not found: {base_path}", file=sys.stderr)
            return 1
        base = RidgeBaseModel.load(base_path)
        if base.target != args.target:
            print(
                f"error: base is for target '{base.target}', not '{args.target}'", file=sys.stderr
            )
            return 1
    try:
        a = assess(
            records,
            references,
            target=args.target,
            assess_tag=args.assess_tag,
            tol_s=args.tol,
            base=base,
            finetune_alpha=args.finetune_alpha,
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(
        f"assess '{a.target}' vs measured cuff: train {a.n_train} pairs, "
        f"assess {a.n_assess} pairs tagged {args.assess_tag!r} "
        f"(measured mean {a.measured_mean:.1f}, sd {a.measured_sd:.1f} mmHg)"
    )
    print(
        f"\n{'model':16s} {'MAE':>6s} {'bias':>6s} {'SD':>6s} "
        f"{'95% LoA':>15s} {'r':>6s} {'<=5':>5s} {'<=10':>5s} {'<=15':>5s}"
    )
    for row in a.rows:
        print(
            f"{row.model:16s} {row.mae:6.2f} {row.bias:+6.2f} {row.sd:6.2f} "
            f"{f'[{row.loa_low:+.1f},{row.loa_high:+.1f}]':>15s} {row.r:6.2f} "
            f"{row.within5:4.0f}% {row.within10:4.0f}% {row.within15:4.0f}%"
        )
    for note in a.notes:
        print(f"\nnote: {note}")
    print("\nbias/LoA/MAE vs the measured cuff value (mmHg); <=N% = share within N mmHg.")
    print("Method comparison against one cuff on your own data, not a clinical validation.")
    return 0


def _cmd_measure(args: argparse.Namespace) -> int:
    from ppgwb.config import device_options, load_config
    from ppgwb.devices import get

    reader = get(args.device)()
    if reader.kind != "reference":
        print(f"error: {args.device} is not a reference device", file=sys.stderr)
        return 2
    opts = device_options(load_config(), args.device)
    for key in ("address", "count", "pause", "scan"):
        if getattr(args, key) is not None:
            opts[key] = getattr(args, key)
    opts["log"] = _log
    if not args.yes:

        def _confirm() -> bool:
            ans = input(
                f"Start {opts.get('count', 1)} measurement(s)? This inflates the cuff. [y/N]: "
            )
            return ans.strip().lower() in ("y", "yes")

        opts["confirm"] = _confirm
    status: list[tuple[str, dict]] = []
    opts["status_sink"] = lambda device, info: status.append((device, dict(info)))
    try:
        refs = asyncio.run(reader.read(**opts))
    except (RuntimeError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    with _store(args) as store:
        new = store.add_references(refs)
        for device, info in status:
            store.add_status(device, info)
        print(f"{len(refs)} measurement(s), {new} new -> {store.path}")
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    with _store(args) as store:
        if args.references:
            for r in store.list_references(args.device, args.n):
                v = r["values"]
                flag = "" if r["ok"] else "  (error)"
                print(
                    f"{r['ref_id']:28s} {datetime.fromtimestamp(r['t_unix']):%Y-%m-%d %H:%M:%S}"
                    f"  {v.get('sys')}/{v.get('dia')} mmHg  pulse {v.get('hr')}{flag}"
                )
            return 0
        for r in store.list(args.device, args.n):
            flag = "" if r["complete"] else "  (incomplete)"
            t0 = datetime.fromtimestamp(r["t0_unix"])
            dur = r["n_samples"] / r["fs"]
            print(
                f"{r['record_id']:36s} {t0:%Y-%m-%d %H:%M:%S}  {r['n_channels']} ch  "
                f"{dur:5.1f} s @ {r['fs']:g} Hz{flag}"
            )
        print(f"total: {store.count()} recordings in {store.path}")
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    from ppgwb.standardize import to_record

    with _store(args) as store:
        try:
            raw = store.get(args.record_id)
        except KeyError:
            print(f"error: recording {args.record_id!r} not found", file=sys.stderr)
            return 1
    rec = to_record(raw)
    out = Path(args.out)
    if args.format == "csv":
        out = out.with_suffix(".csv")
        with out.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_s", *[c.name for c in rec.channels]])
            for t, row in zip(rec.times(), rec.signal.T, strict=True):
                w.writerow([f"{t:.3f}", *[f"{v:g}" for v in row]])
    else:
        rec.save(out)
        out = out.with_suffix(".json")
    print(f"{rec.n_channels} ch x {rec.n_samples} samples (standardized) -> {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ppgwb", description=DISCLAIMER_SHORT)
    parser.add_argument("--version", action="version", version=f"ppgwb {__version__}")
    parser.add_argument(
        "--db",
        type=Path,
        help="SQLite store (default: config or ~/.local/share/ppgwb/ppgwb.sqlite, env PPGWB_DB)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("devices", help="list registered device readers").set_defaults(func=_cmd_devices)

    p = sub.add_parser("scan", help="find supported devices nearby and show their BLE addresses")
    p.add_argument("device", nargs="?", help="only this device kind (e.g. hilo_band)")
    p.add_argument("--timeout", type=float, default=15.0, help="scan duration in seconds")
    p.set_defaults(func=_cmd_scan)

    p = sub.add_parser("pair", help="one-time pairing of your own device (see docs)")
    p.add_argument("device", help="device name, see 'ppgwb devices'")
    p.add_argument("--account", required=True, help="your account e-mail (used only locally)")
    p.add_argument(
        "--address", help="BLE address (default: from config, else scan if exactly one is nearby)"
    )
    p.set_defaults(func=_cmd_pair)

    p = sub.add_parser("read", help="read recordings from a device into the store")
    p.add_argument("device", help="device name, see 'ppgwb devices'")
    p.add_argument("--address", help="BLE address (default: from config)")
    p.add_argument("--mode", choices=["stored", "triggered"], help="hilo_band: what to read")
    p.add_argument("--part", type=int, choices=[1, 2], help="hilo_band triggered: trigger 1 or 2")
    p.add_argument("--count", type=int, help="hilo_band triggered: number of measurements")
    p.add_argument("--pause", type=float, help="hilo_band triggered: seconds between measurements")
    p.add_argument(
        "--delete-after-read",
        action="store_true",
        help="hilo_band stored, EXPERIMENTAL, off by default: delete the recordings "
        "from the band once verifiably stored - only if you do NOT use the "
        "official Hilo app",
    )
    p.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    p.add_argument(
        "--context",
        action="store_true",
        help="hilo_band stored, EXPERIMENTAL: also fetch the raw context data "
        "(presumably motion), read-only; stored undecoded",
    )
    p.set_defaults(func=_cmd_read)

    p = sub.add_parser("train", help="cross-validate feature models (PPG -> reference)")
    p.add_argument("--ppg-device", default="hilo_band")
    p.add_argument("--reference-device", default="hilo_cuff")
    p.add_argument("--target", default="sys", help="reference value to predict (e.g. sys, dia)")
    p.add_argument("--tol", type=float, default=120.0, help="max seconds between PPG and reference")
    p.add_argument("--blocks", type=int, default=5, help="number of time blocks for CV")
    p.add_argument("--loo", action="store_true", help="also leave-one-out CV")
    p.add_argument(
        "--mlp",
        action="store_true",
        help="also evaluate a small MLP (slower; an experiment, off by default)",
    )
    p.add_argument(
        "--calib",
        action="store_true",
        help="predict the residual over a personal cuff baseline",
    )
    p.add_argument(
        "--calib-n",
        type=int,
        default=3,
        help="--calib: earliest N cuff readings that anchor the baseline",
    )
    p.add_argument(
        "--calib-window",
        nargs=2,
        metavar=("FROM", "TO"),
        help="--calib: anchor the baseline on cuff readings within this local-time "
        "resting window (e.g. '2026-12-10 07:00' '2026-12-10 07:30'), "
        "a robust median instead of the earliest --calib-n",
    )
    p.add_argument(
        "--exclude-tag",
        action="append",
        metavar="TAG",
        help="drop reference values carrying this session --tag (e.g. check) so "
        "held-out assessment readings never train a model; repeatable",
    )
    p.add_argument(
        "--base",
        metavar="SPEC.json",
        help="(B) fine-tune an optional pretrained prior instead of training from "
        "scratch; 'default' uses the shipped base; requires --calib",
    )
    p.add_argument(
        "--finetune-alpha",
        type=float,
        default=10.0,
        help="--base: ridge pull toward the prior (higher trusts the base more)",
    )
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("session", help="paired band + cuff measurements (cuff/band comparison)")
    p.add_argument("--count", type=int, default=3)
    p.add_argument(
        "--pause", type=float, default=30.0, help="seconds between measurements (min 10)"
    )
    p.add_argument("--band-address")
    p.add_argument("--cuff-address")
    p.add_argument(
        "--tag",
        help="short local context label stored with each pair, "
        "e.g. rest, post-walk (no personal data)",
    )
    p.add_argument("--yes", action="store_true", help="do not ask before inflating")
    p.set_defaults(func=_cmd_session)

    p = sub.add_parser("coverage", help="is the stored band+cuff data good enough to train yet?")
    p.add_argument("--ppg-device", default="hilo_band")
    p.add_argument("--reference-device", default="hilo_cuff")
    p.add_argument("--target", default="sys", help="reference value to assess (e.g. sys, dia)")
    p.add_argument("--tol", type=float, default=120.0, help="max seconds between PPG and reference")
    p.set_defaults(func=_cmd_coverage)

    p = sub.add_parser(
        "assess",
        help="judge model predictions against tagged cuff readings (ground truth, no calibration)",
    )
    p.add_argument(
        "--assess-tag",
        required=True,
        help="cuff readings with this session --tag are the held-out ground truth",
    )
    p.add_argument("--ppg-device", default="hilo_band")
    p.add_argument("--reference-device", default="hilo_cuff")
    p.add_argument("--target", default="sys", help="value to predict and compare (e.g. sys, dia)")
    p.add_argument("--tol", type=float, default=120.0, help="max seconds between PPG and reference")
    p.add_argument(
        "--base",
        metavar="SPEC.json",
        help="also assess a pretrained prior (B); 'default' uses the shipped base",
    )
    p.add_argument(
        "--finetune-alpha",
        type=float,
        default=10.0,
        help="--base: ridge pull toward the prior when fine-tuning on training reads",
    )
    p.set_defaults(func=_cmd_assess)

    p = sub.add_parser("measure", help="trigger a reference measurement (e.g. cuff)")
    p.add_argument("device", help="reference device name, see 'ppgwb devices'")
    p.add_argument("--address", help="BLE address (default: discover / from config)")
    p.add_argument("--count", type=int, help="number of measurements")
    p.add_argument("--pause", type=float, help="seconds between measurements (min 10)")
    p.add_argument("--scan", type=float, help="scan timeout (s)")
    p.add_argument("--yes", action="store_true", help="do not ask before inflating")
    p.set_defaults(func=_cmd_measure)

    p = sub.add_parser("list", help="list stored recordings or reference values")
    p.add_argument("-n", type=int, default=20)
    p.add_argument("--device")
    p.add_argument("--references", action="store_true", help="list reference values instead")
    p.set_defaults(func=_cmd_list)

    p = sub.add_parser(
        "import-references", help="import reference values (e.g. blood pressure) from a CSV file"
    )
    p.add_argument("file", help="CSV file, see docs/reference-values.md")
    p.add_argument(
        "--device",
        default="reference",
        help="name to store them under, used later as --reference-device (default 'reference')",
    )
    p.add_argument(
        "--map",
        action="append",
        metavar="FIELD=COLUMN",
        help="column for a field if the name differs, e.g. --map time=Datum (repeatable)",
    )
    p.add_argument("--delimiter", help="column separator (default: detected)")
    p.add_argument("--tag", help="tag for all imported values, e.g. 'check'")
    p.add_argument("--dry-run", action="store_true", help="only check the file, store nothing")
    p.set_defaults(func=_cmd_import_references)

    p = sub.add_parser("report", help="write a PDF report (sections selectable)")
    p.add_argument("out", help="output PDF path")
    p.add_argument(
        "--sections",
        help="comma-separated sections in order; default "
        "'recordings,predictions'; also 'models' (comparison)",
    )
    p.add_argument(
        "--models", help="predictions: saved model set to apply (default: the shipped prior)"
    )
    p.add_argument("--device", default="hilo_band", help="device of the recordings")
    p.add_argument("--last", type=int, default=10, help="recordings: the latest N (default 10)")
    p.add_argument(
        "--with-reference",
        action="store_true",
        help="recordings: only those with a reference reading within 2 min",
    )
    p.add_argument(
        "--reference-device",
        default="hilo_cuff",
        help="where reference values come from: a device, or the name given at "
        "'ppgwb import-references' (default hilo_cuff)",
    )
    p.add_argument("--id", action="append", help="recordings: this record id (repeatable)")
    p.add_argument(
        "--from",
        dest="time_from",
        metavar="FROM",
        help="recordings: start, local time, e.g. '2026-12-12 08:00'",
    )
    p.add_argument("--to", dest="time_to", metavar="TO", help="recordings: end, local time")
    p.add_argument("--channel", type=int, default=0, help="channel to analyse (default 0)")
    p.add_argument(
        "--exclude-tag",
        action="append",
        help="models: leave cuff readings with this session tag out (repeatable)",
    )
    p.add_argument(
        "--no-prior", action="store_true", help="models: do not show the shipped base prior (B)"
    )
    p.add_argument(
        "--finetune-alpha",
        type=float,
        default=10.0,
        help="models: how strongly the fine-tuned prior stays at the prior",
    )
    p.add_argument(
        "--calib-window",
        nargs=2,
        metavar=("FROM", "TO"),
        help="models: personal offset from the cuff readings in this resting window "
        "(local time); they are then not used for training",
    )
    p.set_defaults(func=_cmd_report)

    p = sub.add_parser("battery", help="battery level history (recorded on every read and session)")
    p.add_argument("--device", help="only this device, e.g. hilo_band")
    p.add_argument("--days", type=float, help="only the last N days")
    p.set_defaults(func=_cmd_battery)

    p = sub.add_parser(
        "context", help="hilo_band, EXPERIMENTAL: decoded context data per 10-minute window"
    )
    p.add_argument("--device", default="hilo_band", help="device (default hilo_band)")
    p.add_argument("--from", dest="time_from", metavar="FROM", help="start, local time")
    p.add_argument("--to", dest="time_to", metavar="TO", help="end, local time")
    p.add_argument("--daily", action="store_true", help="one line per day with totals")
    p.add_argument("--csv", metavar="PATH", help="write all windows incl. unknown fields as CSV")
    p.set_defaults(func=_cmd_context)

    p = sub.add_parser("export", help="export one recording in the standard format")
    p.add_argument("record_id")
    p.add_argument("out", help="output path without extension")
    p.add_argument(
        "--format",
        choices=["record", "csv"],
        default="record",
        help="record = PPGRecord .npz + .json (default), csv = time + channels",
    )
    p.set_defaults(func=_cmd_export)

    args = parser.parse_args(argv)
    print(f"# {DISCLAIMER_SHORT}", file=sys.stderr)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
