# Workflow: Hilo band and cuff

This describes the end-to-end flow supported by this repository for the Hilo devices: reading
raw PPG from the band, taking near-simultaneous cuff reference values, and building and checking
models that approximate the cuff reference from the band's PPG.

```
┌──────────┐  BLE (read-only)   ┌───────────────────────┐
│  band    │ ─────────────────▶ │ ppgwb read hilo_band  │──▶ raw PPG recordings (X)
│ (PPG)    │                    └───────────────────────┘        │
└──────────┘                                                      │
┌──────────┐  BLE (inflates)    ┌───────────────────────┐        │  stored together
│  cuff    │ ─────────────────▶ │ ppgwb measure hilo_cuff│──▶ reference values (Y)
└──────────┘                    └───────────────────────┘        │
                                                                  ▼
                   PPGRecord ──▶ features ──▶ model: PPG features → cuff reference
```

The cuff is the **reference** (ground truth for this workflow): a model learns to approximate
the cuff's blood-pressure-related values from features of the band's pulse wave.

## 0. One-time setup

- Pair the band: `ppgwb pair hilo_band --address <MAC> --account <your-account-email>`
  (see [band docs](../devices/hilo_band.md#pairing)).
- Pair the cuff once via BlueZ (see [cuff docs](../devices/hilo_cuff.md#prerequisites)).
- Put both addresses in `~/.config/ppgwb/config.toml` (not committed).
- `pip install -e ".[ble,ml]"`.
- Switch off Bluetooth on the phone while using the devices from the computer.

## 1. Collect paired data

Wear the band on one wrist and the cuff on the **other** upper arm (same arm → the inflation
cuts off the PPG). Run paired measurements: each starts a 30 s band recording and a cuff
measurement at the same time.

```bash
ppgwb session --count 3 --pause 30 --tag rest
```

Each pair stores one PPG recording (`source = paired`) and one reference value, linked by
near-identical timestamps. After each pair the session prints the cuff reading and whether it
succeeded, so you notice a failed inflation or a dropped recording immediately. `--tag` attaches
an optional local context label (e.g. `rest`, `post-walk`) to help explain reference variation
later - keep it free of personal data.

### What makes the data useful (collect for spread, not volume)

A single-subject model can only learn a trend if the reference value actually **varies**. Nine
measurements taken back-to-back at one sitting look like data but teach nothing, because the
blood pressure barely moved. Aim for measurements **spread across days and states** (resting,
after mild activity, morning vs evening), not one long burst.

Check readiness at any time:

```bash
ppgwb coverage --target sys
```

It pairs the stored recordings with cuff values and reports: how many pairs are **usable** (cuff
succeeded, PPG quality acceptable), the **spread** of the reference (range and standard
deviation), the median band signal quality, and how many distinct **days** are covered - then a
plain verdict on what is still thin. The thresholds (`recording.coverage`: ~20 usable pairs,
reference sd ≥ 6 mmHg, ≥ 3 days) are heuristics for a single subject, not hard rules. Collect
until the spread and count stop being flagged before reading much into model results.

<a id="paired-session"></a>
### Paired session details

`ppgwb.recording.paired_session` connects to both devices and runs
band trigger (part 2) and cuff measurement concurrently (`asyncio.gather`), repeating with a
recovery pause. It changes no calibration on the band and only reads/measures.

You can also collect the two streams separately:

```bash
ppgwb read hilo_band --mode triggered --part 2    # PPG recording(s)
ppgwb measure hilo_cuff                            # reference value
```

## 2. Features

Standardize each recording and extract pulse-wave features:

```python
from ppgwb.io import RawStore
from ppgwb.standardize import to_record
from ppgwb.features import features_from_record

with RawStore() as store:
    records = [to_record(r) for r in store.iter("hilo_band")]
feature_rows = [features_from_record(r) for r in records]
```

See [features](../features.md) for the full list.

## 3. Pairing features with the reference

Match each PPG recording to the nearest cuff measurement in time (both timestamps are Unix
time, UTC, from the devices themselves) to build a training table of
`features → cuff reference`.

## 4. Models

Train and evaluate with time-aware validation (neighbouring recordings are correlated; random
K-fold leaks information). See [models](../models.md).

- Target: the cuff value (or the cuff value minus a calibration offset).
- Report errors as a method comparison on your own dataset, with its size and period stated.
  This is not a clinical validation. See [DISCLAIMER.md](../../DISCLAIMER.md).

## 5. Assess predictions against measured blood pressure

Separately from cross-validation, you can judge how close a model's prediction comes to a *real*
cuff measurement, using the cuff purely as ground truth — no calibration, no training on those
readings. Record deliberate spot-checks with a tag, then assess against them:

```bash
ppgwb session --count 1 --tag check     # cuff + band, marked as a check (repeat over days)
ppgwb assess --assess-tag check --target sys
ppgwb assess --assess-tag check --target dia
```

The tagged readings are held out as ground truth (and their recordings are kept out of training);
every other cuff reading trains the models. The report gives bias, limits of agreement, MAE,
correlation and the share within 5/10/15 mmHg per model. For this to mean anything, collect check
readings **across a real range of blood pressure and over several days**, not a cluster of similar
values. See [models](../models.md).

Keep the same readings out of `ppgwb train` so the two uses stay separate:

```bash
ppgwb train --target sys --exclude-tag check
```

`--exclude-tag` drops every reference carrying that session tag before pairing (repeatable), so an
assessment reading never also serves as a training label.

## Scope

This workflow covers the **cuff ↔ band** comparison and the models built on it. Everything here
uses only the two devices and your own computer.
