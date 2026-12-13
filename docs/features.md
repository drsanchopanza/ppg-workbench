# Features

All features are computed on a standardized record (pulse peaks pointing up). The entry point
is `ppgwb.features`:

```python
from ppgwb.features import extract_features, features_from_record, FEATURE_KEYS

feats = extract_features(record.signal[0], record.fs)  # dict, one channel
feats = features_from_record(record, with_time_of_day=True)
```

Features that cannot be computed (too few clean beats) are `NaN`. `FEATURE_KEYS` lists all keys
in a fixed order – useful as a stable feature vector for models and for a portable export.

## Two signal paths

- **Timing** – band-pass 0.5–8 Hz, then beat detection (`features.beats.detect_beats`,
  MSPTDfast v2).
- **Shape** – mild 12 Hz low-pass; each beat segmented foot-to-foot and linearly detrended
  (baseline removed, shape kept), resampled to the median length and averaged into a mean
  pulse wave. Shape features are computed on the normalized mean wave.

## Timing (`features.timing`)

| Feature | Definition |
|---|---|
| `n_beats` | Number of detected onsets. |
| `ibi_frac_ok` | Fraction of inter-beat intervals that are plausible. |
| `ibi_mean_s` | Mean inter-beat interval (s). |
| `hr_mean` | 60 / median IBI (1/min). |
| `sdnn_ms` | Standard deviation of IBIs (ms). |
| `rmssd_ms` | Root mean square of successive IBI differences (ms). |
| `hr_cv` | Coefficient of variation of the beat-to-beat rate. |

Implausible intervals and missed/double beats are removed before the statistics
(`timing.clean_ibi`).

![Detected feet and inter-beat intervals](figures/beats_intervals.png)

Each interval runs from one detected foot (pulse onset) to the next. The lower panel shows how
the intervals vary over the 30 s - that variation is what `sdnn_ms` and `rmssd_ms` summarize.

## Signal / amplitude

| Feature | Definition |
|---|---|
| `amp_filt` | Median pulse amplitude on the band-passed signal (foot to next peak). |
| `signal_mean`, `signal_std` | Mean and standard deviation of the standardized signal (device-dependent amplitude; use with care across devices). |

## Morphology (`features.morphology`)

Computed on the normalized mean pulse wave with peak index `ip`:

![Mean pulse wave with features, and its second derivative](figures/pulse_wave_features.png)

Left: every clean beat (grey), cut foot to foot and stretched to the same length, and their
mean (blue), scaled to a peak of 1. Rise time, widths and the area up to the peak are read off
this wave. Right: its second derivative, the acceleration plethysmogram (APG), with the points
`a`, `b` and `e` behind `apg_ba` and `apg_ea`.

| Feature | Definition |
|---|---|
| `t_rise_s` | Foot → peak time. |
| `rise_frac` | `t_rise` / beat length. |
| `slope_max_n` | Maximum upslope of the normalized wave (1/s). |
| `w25_s`, `w50_s`, `w75_s` | Width above 25 / 50 / 75 % of the peak height. |
| `t_decay50_s` | Peak → 50 % decay. |
| `t_dia_s` | Peak → next foot. |
| `area_sys_frac` | Area up to the peak / total area. |
| `skew`, `kurt` | Skewness and kurtosis of the mean wave. |
| `apg_ba`, `apg_ea` | b/a and e/a of the acceleration plethysmogram (2nd derivative); classic stiffness indices. |
| `quality` | Mean correlation of individual beats with the mean wave. |
| `stXX_s`, `dtXX_s`, `dtstXX` | Rise/decay times at heights XX = 10/25/33/50/66/75 % and their ratio (Thambiraj et al. 2020). |

## Quality (`features.quality`)

`signal_quality(signal, fs)` returns screening indices (`QUALITY_KEYS`):

| Index | Meaning |
|---|---|
| `skewness_sqi` | Skewness of the band-passed signal; higher = better PPG quality (Elgendi 2016). |
| `template_match` | Mean correlation of beats with the ensemble-average beat (consistency). |
| `beat_fraction` | Fraction of physiologically plausible inter-beat intervals. |

These are descriptive screening indices, not a medical judgement.

![A clean and a disturbed recording](figures/quality_compare.png)

Top: a clean recording - beats look alike, so they lie close to their mean. Bottom: a
recording with movement around 2 s and 20 s - single beats differ more from the mean, a few
intervals are implausible, and both indices drop. `quality` (in the morphology features) is the
same idea as `template_match`, computed on the shape path.

## Notes

- Shape features depend on the sampling rate; a feature vector is only comparable across
  recordings taken at the same (or resampled to the same) rate.
- The ported implementation reproduces the reference implementation exactly on test signals.
