# Example dataset

A tiny, de-identified sample for running the pipeline without any hardware. **It is a demo,
not a dataset release, and not a basis for any health claim** (see
[DISCLAIMER.md](../../DISCLAIMER.md)).

## Contents

- `sample-NN.npz` / `sample-NN.json` — 8 PPG recordings in the `PPGRecord` format (2 channels,
  30 s, 100 Hz, pulse peaks up), from a Hilo band.
- `references.json` — the paired Hilo cuff reference value for each recording
  (`sys`, `dia`, `map`, `hr`).
- `references.csv` — the same values in the CSV import format, plus one row averaging them over
  the whole period (an example of an interval value).

## Provenance and de-identification

- Source: paired band + cuff measurements from a single subject, produced with the tool
  `examples/tools/extract_sample.py`.
- Timestamps were shifted so the first recording is `2020-01-01T00:00:00Z`; only the relative
  spacing between recordings is kept. Real dates and time of day are removed.
- Device serial numbers, firmware versions, raw trailers and unknown header fields were
  dropped. A single pseudonymous subject id (`subject-01`) is used.
- What remains is the PPG waveform (arbitrary units) and the cuff reference numbers.

## Caveats

- One subject, 8 recordings: far too small to train or validate a real model. It exists only
  to exercise the code end-to-end.
- The cuff values are a reference for method comparison, not ground truth about anyone's health.
