# Reference values from other sources

Models are trained and checked against **reference values**: blood pressure (or heart rate)
measured some other way at about the same time as a PPG recording. The cuff reader
([devices/hilo_cuff.md](devices/hilo_cuff.md)) stores them directly. Values from anywhere else
come in as a CSV file:

```bash
ppgwb import-references my_values.csv --device app --dry-run   # check the file first
ppgwb import-references my_values.csv --device app             # store them
```

The name after `--device` is how you select these values later:

```bash
ppgwb coverage --reference-device app --target sys       # which recordings have a value nearby
ppgwb assess --reference-device app --assess-tag check   # compare models with them
ppgwb train --reference-device app --target sys
ppgwb report fit.pdf --with-reference --reference-device app --last 5
```

Re-importing the same file adds nothing twice (one value per device and second).

## File format

One row per value; a header row names the columns. Comma, semicolon or tab separated (detected),
decimal point or comma.

| column | meaning |
|---|---|
| `time` | when the value was measured: ISO 8601 (`2026-12-13 08:15`, `2026-12-13T08:15:00+01:00`) or unix seconds. Without a time zone it is read as **local time** |
| `start`, `end` | instead of `time`: the period an **averaged** value covers (see below) |
| `sys`, `dia`, `map`, `hr` | the values; at least one per row, empty cells are allowed |
| `tag` | optional label, e.g. `check` for values kept out of training |
| `source` | optional free text, stored with the value |

Different column names are mapped with `--map`, e.g. a German export:

```bash
ppgwb import-references export.csv --device app --map time=Datum --map sys=Systole --map dia=Diastole
```

An example file is [`examples/data/references.csv`](../examples/data/references.csv).

## Single values and averages

- **Single values** (`time`) are paired with the recording closest in time, within 2 minutes
  by default. Use them to train and to check models.
- **Averages** (`start` and `end`): some apps and health platforms export only values averaged
  over a period. They are stored and can serve as your personal baseline (offset), but they are
  **never paired with a single 30-second recording** - an average over an hour says little about
  one moment.

## Where to get your own values

The simplest way is often by hand: copy the readings shown in your device's app into a table, one
row per reading with its time, and save it as CSV (any spreadsheet program can). Otherwise use the
official ways a device maker or platform offers for your own data: an export function in the app, a health data platform on your phone (for example Android Health Connect) together with
an app that exports it as CSV, or a request for a copy of your data from the provider (in the EU
you have a right to it under the GDPR and the Data Act). Check what the values are: measured
single readings, or values derived or averaged by the provider. A comparison with derived
values shows how close two estimates are to each other, not how close either is to a measurement.
