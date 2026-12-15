# Models

A model learns to approximate a **generic target** from PPG features. Usually the target is the
**cuff reference** (e.g. `sys` or `dia`); any reference value works.

```python
from ppgwb.labeling import pair_by_time
from ppgwb.models import FeatureDataset
from ppgwb.models.train import cross_validate

pairs = pair_by_time(records, references, tol_s=120)  # recordings ↔ cuff values by time
ds = FeatureDataset.from_pairs(pairs, target="sys").drop_constant()
results = cross_validate(ds, n_blocks=5, loo=True)
```

Or from the command line, once a paired session is stored:

```bash
ppgwb train --target sys            # PPG features -> cuff sys, time-blocked CV
ppgwb train --target dia --loo
```

## Dataset

`FeatureDataset` holds the feature matrix `X`, the target `y`, the recording times `t` (for
time-aware CV), the feature names and the target name. `from_pairs` computes features for each
paired recording; `drop_constant()` removes zero-variance features. Set `with_shape=True` to
also keep the [shape vector](#shape-models).

## Calibration offset (`models` target centering, `labeling.calibration`)

A person's absolute level is a large, person-specific constant; the pulse waveform carries the
*trend* around it. Removing that constant first lets a model spend its capacity on the trend, and
it helps models that regularize strongly toward the training mean (`krr(rbf)`).

The baseline is estimated directly from **cuff reference values** read over Bluetooth:

```python
from ppgwb.labeling import split_calibration, personal_offset, subtract_offset

cal, trend = split_calibration(cuff_refs, n_cal=5)  # earliest 5 = calibration window
offset = personal_offset(cal)  # {"sys": .., "dia": ..} median baseline
residual_refs = subtract_offset(trend, offset)  # predict the residual over the baseline
```

**Avoid leakage:** estimate the offset on a *separate* calibration window and form residuals on
the remaining references - never subtract a measurement from itself. `split_calibration` enforces
the separation (by count `n_cal`, by time `cal_until_unix`, or by a resting `window`). Add the
offset back to a predicted residual to recover an absolute value. This needs several cuff
measurements over time: a few to anchor the baseline, the rest as the trend to learn.

**Robust anchor:** a single cuff reading is noisy (white-coat effect, posture, time of day), so
the baseline is a *median*, not one measurement. To anchor it on a deliberate resting period, pass
`personal_offset(refs, window=(start_unix, end_unix), min_n=3)`: only readings inside the window
count, and `min_n` rejects a window too thin to trust.

From the command line, `--calib` makes `train` use this baseline - it comes from your own cuff
readings:

```bash
ppgwb train --target sys --calib --calib-n 3     # earliest 3 cuff readings anchor the baseline
```

The earliest `--calib-n` cuff values set the personal baseline; the model then learns the
residual for the remaining (later) cuff values. Because baseline and trend come from the same
sparse source, this only becomes informative once you have cuff readings spread across time with
real variation - collect them with repeated `ppgwb session` runs.

## Validation

PPG recordings close in time are strongly correlated, so random K-fold leaks information and
overstates performance. Use `blocked_time_splits` / `blocked_cv_predict` (contiguous time
blocks as test sets); select hyperparameters and features **inside** each fold (the built-in
models do). The same applies one level down: the inner CV that picks hyperparameters uses
contiguous, **unshuffled** folds, because shuffled inner folds put neighbouring recordings on both
sides of a split and quietly favour too little regularization. `cv_predict` with `LeaveOneOut` is
available for small samples. `evaluate` returns MAE, Pearson r and the variance ratio
`var(pred)/var(y)` (near 0 means a flat prediction, above 1 means the prediction scatters more
than the target itself).

## Assessing predictions against measured values (`recording.assess`)

Cross-validation estimates how a model generalizes on the pooled data. A separate question is:
**how close does the model's PPG-based prediction come to an independently measured blood
pressure?** `recording.assess` answers that against cuff readings used purely as ground truth —
it is not calibration (no offset is set) and not training (the assessment readings never train a
model). You mark the ground-truth cuff readings with a session tag; everything else trains the
models, a recording that pairs with an assessment reading is held out of training too, and each
model predicts an absolute value that is compared with the measured cuff value.

```bash
ppgwb session --count 1 --tag check     # record a deliberate spot-check (cuff + band)
ppgwb assess --assess-tag check --target sys
```

The report gives, per model, the standard method-comparison statistics: **bias** (mean of
prediction − measured; positive means the model reads high), the error **SD**, **MAE**, the 95%
**limits of agreement** (`bias ± 1.96·SD`, Bland-Altman), Pearson **r**, and the share of
predictions **within 5 / 10 / 15 mmHg**. The within-threshold shares are descriptive numbers, not
a medical accuracy standard — this is a method comparison against one cuff on your own data, not a
clinical validation. It warns when the assessment set is too small or spans too little real
blood-pressure range for the numbers to mean anything.

Pass `--base default` (or a path) to also score the pretrained prior (B) against the cuff: a
`base(prior)` row (the prior untouched) and a `base(ft a=..)` row (fine-tuned on the training
readings). Both predict a residual, so the personal cuff baseline is added back to mmHg. This is
the honest test of whether the prior helps — on a held-out measurement the prior can beat training
from scratch, while fine-tuning on a flat, low-signal training set can make it worse.

## Default models (`models.baselines.feature_models`)

| Name | What |
|---|---|
| `mean` | Predicts the training mean (baseline). |
| `linear(hr)` | Linear regression on heart rate only. |
| `ridge(all)` | Ridge on all features (standardized, median-imputed). |
| `topk-ridge` | Ridge on the 3 features with highest \|Spearman\| to the target, selected inside each fold. |
| `random-forest` | Shallow random forest. |
| `krr(rbf)` | Kernel ridge (RBF), hyperparameters by inner CV. |
| `avg(krr+rf)` | Equal-weight mean of `krr(rbf)` and `random-forest`. |
| `moe(sqi)` | Quality-gated mixture of experts: route each recording to `krr(rbf)` or `random-forest` by signal quality. |
| `mlp` | *Opt-in experiment* (`--mlp`): small neural network, size and regularization by inner CV. |

### How they work

The models span a deliberate range from "assume a straight line" to "assume almost nothing", so
that comparing them tells you how much structure the data really supports. All of them impute
missing feature values with the per-column median first.

- **`mean` — the baseline.** Ignores the features and always predicts the average target of the
  training data. Every other model has to beat this to be worth anything; its error is the
  spread of the target itself. If a model only matches `mean`, the features carried no signal.

- **`linear(hr)` — one-feature sanity check.** Ordinary least squares on heart rate alone. Heart
  rate correlates with many physiological targets, so this shows how far a single obvious number
  gets you before any pulse-shape features are used.

- **`ridge(all)` — regularized linear.** A linear model over all features: prediction is a
  weighted sum of the (standardized) features. "Ridge" adds an L2 penalty that shrinks the
  weights toward zero, controlled by `alpha`. That penalty is what makes a linear fit usable when
  features are many and correlated (as pulse-shape features are): without it the weights blow up
  and overfit. Larger `alpha` = smoother, more conservative; very large `alpha` collapses toward
  the `mean` baseline. Assumes the target is roughly a linear function of the features.

- **`topk-ridge` — sparse linear.** Same idea, but first keeps only the 3 features with the
  strongest (Spearman) rank-correlation to the target, then fits ridge on those. The selection
  happens **inside each CV fold** so the test fold never influences which features are chosen.
  Useful when you suspect only a few features matter and want a model that is easy to read.

- **`random-forest` — non-linear, local.** An average of many decision trees, each trained on a
  bootstrap sample and splitting the feature space into boxes. The prediction for a recording is
  the mean target of the training recordings that fall in the same boxes. It captures
  interactions and non-linear thresholds without being told the form, and is robust to outliers
  and irrelevant features. Two limits matter here: it is kept **shallow** (small depth) to avoid
  memorizing a small dataset, and because it only ever averages training targets it **cannot
  extrapolate** beyond the range it has seen — new data that drifts outside the training range is
  pulled back toward it.

- **`krr(rbf)` — non-linear, global and smooth.** Kernel ridge regression with a radial-basis
  (Gaussian) kernel. The kernel measures similarity between two recordings as a smooth function
  of the distance between their feature vectors; the prediction is a similarity-weighted
  combination of the training targets, so recordings that look alike get similar predictions. Two
  hyperparameters set the behaviour: `gamma` is the kernel width (how quickly "similar" falls off
  with distance — large `gamma` = very local, small `gamma` = very smooth), and `alpha`
  regularizes, shrinking the solution toward zero. Both are chosen by an inner CV. KRR gives a
  smooth, globally consistent surface, which tends to fit pulse-shape-to-target relationships
  well. Kernel ridge has no intercept: on its own, the shrinkage pulls predictions toward zero,
  most of all for recordings unlike the training set. `krr(rbf)` therefore centers the target
  (subtracts the training mean before fitting and adds it back after), so it falls back to the
  training mean instead. A residual target is still preferable, because the personal level then
  does not have to be learned at all.

- **`avg(krr+rf)` — equal-weight ensemble.** The mean of the `krr(rbf)` and `random-forest`
  predictions. A smooth global model and a local tree model make partly uncorrelated errors, so
  averaging them is never worse than the worse of the two and often beats both — but it also
  dilutes the stronger model when one clearly leads, so it helps most when the two are close.

- **`moe(sqi)` — quality-gated mixture of experts.** Routes each recording to one of the two
  experts by a gate feature (the pulse-shape `quality`, a template-match score). Recordings at or
  above the training-median quality go to `krr(rbf)` (the sharper but more sensitive expert); the
  rest, and any recording with a missing quality value, go to `random-forest` (the more robust
  expert). The threshold is the median on the **training fold only**, so it does not leak across a
  time-aware split. The idea is to let the sensitive model handle clean signals and the robust one
  absorb the noisy ones; it earns its keep only when the data actually contains a spread of signal
  quality.

Both ensembles appear automatically in `ppgwb train` and `ppgwb assess`; `moe(sqi)` is included
only when the `quality` feature is present in the matrix.

- **`mlp` — small neural network (opt-in experiment).** A multi-layer perceptron with one hidden
  layer of 4, 8 or 16 units over the standardized features, trained with `lbfgs` (reliable
  convergence on small data, unlike the default `adam`) and a strong L2 penalty (`alpha` 10–300);
  size and `alpha` are chosen by the time-ordered inner CV. It is **off by default** — enable it
  with `ppgwb train --mlp` — because its grid search is much slower than the other models.

  > **Status on small data.** On a single-person dataset of roughly 150 paired recordings, the
  > MLP trailed `krr(rbf)`, `random-forest` and both ensembles in every validation scheme tried
  > (time-blocked CV, forward hold-out, nested CV), by about 1 mmHg MAE in cross-validation, and
  > its predictions scattered more than the target (`varR` above 1). The cause is not established;
  > note that on few samples a kernel model like `krr(rbf)` already covers most of what a small
  > network can add on the same features. The MLP is kept as an experiment to **re-evaluate as
  > the dataset grows** — with more people and more variation it may catch up. A fairer test of
  > neural networks would learn from the pulse waveform itself rather than the engineered
  > features.

## Base model and fine-tuning (`models.portable`)

There are two ways to get a model for your own device:

* **A - train from scratch.** Train on your own reference values (cuff or another method). This
  is the default `ppgwb train`; nothing is assumed about your physiology.
* **B - fine-tune a pretrained prior.** Start from an optional base model and let your own cuff
  data adjust it:

  ```bash
  ppgwb train --calib --base default --exclude-tag check
  ppgwb train --calib --base path/to/ridge_sys.json --finetune-alpha 3
  ```

A `RidgeBaseModel` is a plain linear model over the fixed feature vector that predicts the
**residual over a personal baseline** - a blood-pressure *deviation*, never an absolute value.
It carries its own imputation/standardization and serializes to a small JSON artifact, so it is
self-contained. The personal offset that turns the deviation into mmHg always comes from *your*
calibration (`--calib`), so a base holds no absolute levels and no offsets - only how pulse shape
maps to a deviation. For that reason `--base` requires `--calib`.

Fine-tuning is a ridge penalty toward the base weights,
`||y - Xw||^2 + alpha*||w - w_base||^2`: a large `--finetune-alpha` trusts the base, a small one
adapts freely to your data. `ppgwb train --base` reports the untouched prior, the fine-tuned
model (time-blocked CV), and the from-scratch models side by side, so you can see whether the
prior actually helps on your data.

A shipped base (`--base default`) is an **experimental, personal prior fitted on one person's
reference values**. Whether it transfers to anyone else is unproven; treat it as a starting point
to fine-tune, not a validated or universal model. See [DISCLAIMER.md](../DISCLAIMER.md).

## Shape models

`models.shape.shape_vector(signal, fs)` returns the normalized mean pulse wave resampled to 64
points plus its first derivative (128 values) - the waveform the manufacturer's function
effectively depends on. Use it as input to PLS / PCA+Ridge / Gaussian-process models.

## Interpretation (`models.interpret`)

- `permutation_importance` - increase in blocked-CV MAE when a feature (or a correlated
  **group** of features, `FEATURE_GROUPS` / `group_columns`) is permuted in the test fold.
- `partial_dependence` - mean prediction as one feature is swept over its range.

## Reporting

Report errors as a method comparison on a stated dataset (size, number of subjects, period).
Results on small single-subject datasets say little about other people and are **not** a
clinical validation. See [DISCLAIMER.md](../DISCLAIMER.md).
