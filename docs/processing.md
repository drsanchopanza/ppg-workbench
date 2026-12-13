# Processing

Device-independent steps in `ppgwb.standardize.pipeline`. Each returns a new `PPGRecord` and
appends itself to `history`.

| Step | Purpose |
|---|---|
| `resample(rec, fs=100)` | Common sampling rate (polyphase resampling). |
| `remove_baseline(rec)` | Remove linear trend. |
| `bandpass(rec, 0.5, 8)` | Band-pass for beat timing (zero-phase Butterworth). |
| `zscore(rec)` | Per-channel normalization, makes devices comparable in scale. |
| `standard_pipeline(rec)` | resample → detrend → z-score. |

Typical use: beat **timing** on a band-passed signal, pulse **shape** on a mildly low-passed
signal (a band-pass distorts the wave shape).

## What the steps do to a real recording

![From device values to the two signal paths](figures/processing_steps.png)

30 s from a wrist band at 100 Hz:

1. **Device values** as the band delivers them, in arbitrary units. This band reports pulses
   pointing down, and the slow drift (breathing, small movements, sensor contact) is larger
   than the pulses themselves.
2. **Standardized**: the device adapter inverts the signal so pulse peaks point up; the
   pipeline removes the linear trend and z-scores it. The slow drift remains - that is fine for
   storage and comparison, but not yet for analysis.
3. **Timing path**: the 0.5-8 Hz band-pass removes the drift and leaves one clean oscillation
   per heart beat, on which beats are detected (peaks and feet). See
   [features.md](features.md#timing-featurestiming).
4. **Shape path**: only a mild 12 Hz low-pass, so the shape of each pulse survives; beats are
   then cut out foot to foot and averaged into a mean pulse wave (see
   [features.md](features.md#morphology-featuresmorphology)).

Figures are generated from the bundled example data by
[`figures/make_figures.py`](figures/make_figures.py).
