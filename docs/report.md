# PDF report

`ppgwb report` writes one PDF made of **sections**. Choose which sections appear, and in which
order, with `--sections`; without it, the report has `recordings` and `predictions`.

```bash
pip install -e ".[ml]"                                     # needs matplotlib
ppgwb report out/report.pdf                                # latest 10 recordings
ppgwb report out/report.pdf --sections recordings --last 3
ppgwb report out/report.pdf --from "2026-12-12 08:00" --to "2026-12-12 20:00"
ppgwb report out/report.pdf --id hilo_band:stored:1797108949
```

The report is a **technical** document for inspecting data and models, not a measurement
report. Every page carries the disclaimer. Model outputs, once a model section exists, are
labelled as experimental, are always shown together with their error, and are never classified
against clinical ranges.

## Sections

| Section | Content |
|---|---|
| `recordings` | one page per recording: signal, beats, pulse wave, features |
| `predictions` | one page per recording: what already-trained models say about it |
| `models` | opt-in model comparison: every model retrained without the recording, with its error |

Planned: `data` (overview of recordings, references and features over time) and model
agreement plots over all recordings (predicted vs. reference, Bland-Altman).

For one recording with everything:

```bash
ppgwb report out/one.pdf --id hilo_band:stored:<unix time>
```

### `recordings`

One page per selected recording, showing exactly what the models see:

1. **Device values** - the native samples, before standardization.
2. **Standardized signal and detected beats** - the signal from the device adapter (own scale,
   in grey), the 0.5-8 Hz band-passed signal used for timing, with detected peaks and feet.
3. **Mean pulse wave** - all clean beats, foot to foot, with the mean and +/- 1 SD.
4. **Interval between beats** - foot-to-foot intervals; spikes point to missed or extra beats.
5. **Features** - the full feature vector, as used by the models
   (definitions: [features.md](features.md)).

The header line shows the quality indices; a recording with missing packets is marked
`INCOMPLETE`.

Selection options: `--last N` (default 10), `--id ID` (repeatable), `--from`/`--to` (local
time), `--device`, `--channel`.

### `predictions`

Applies **already-trained** models to each recording - nothing is trained, no reference value
is involved. The page shows the band-passed signal and a table *model | sys | dia*, each model
with its typical error (its cross-validated MAE from when it was trained).

- `--models PATH` applies a saved model set (`ppgwb.models.fitted.FittedModelSet`), created
  with `fit_model_set(...)` from your own training data and saved with `.save(path)`.
  Model sets are Python pickles: load only files you created.
- Without `--models`, the shipped base prior (B) is applied, with the median of your stored
  cuff readings as personal offset. Without any cuff readings the values are shown as
  deviations from your baseline.

The output is what research models make of a recording, not a measurement.

**How well do the models fit you?** If a cuff reading was taken within 2 minutes of the
recording (e.g. with `ppgwb session --tag check`), the page also shows that reading and each
model's deviation from it (`d = model output - cuff`), as a table and as one dot per model. The
cuff reading is never used for the prediction, and with the shipped prior it is also kept out
of the personal offset (as are all readings tagged `check`). To get exactly these recordings:

```bash
ppgwb report out/fit.pdf --with-reference --last 5
```

One reading says little: judge the fit over many recordings, ideally taken in different
conditions (rested, after walking, morning, evening).

### `models`

For each selected recording and for `sys` and `dia`, every model of the workbench is trained on
all **other** recordings and predicts this one, so the recording never judges itself. The page
shows, per model:

- the **prediction**, with a bar of +/- its **cross-validation MAE** (time-blocked, on the
  training data) - a prediction is never shown without its error;
- the CV correlation `r`;
- if a reference reading is paired with this recording, the reference (dashed line) and each
  model's absolute deviation from it.

Models work in residual space (value minus your personal offset, see [models.md](models.md));
the offset is added back for display and drawn as a dotted line. The shipped base prior (B) is
shown as an extra row; leave it out with `--no-prior`. Cuff readings from assessment sessions
can be kept out of training with `--exclude-tag check`.

With few reference readings the numbers are fragile: the page states how many training pairs
there are. Read the output as "what the models make of this recording", not as a value.

**Training source.** By default the section trains on the reference device's readings (the
cuff). The source is pluggable: `build_report(..., model_source=...)` accepts any object with
`label` and `training_set(subject, target) -> TrainingSet` (see
`ppgwb.report.sections.models`), e.g. for another reference method.

## Adding a section

Write a function `section(ctx: ReportContext) -> None` in `src/ppgwb/report/sections/`, draw
pages with `fig = ctx.new_page(title)` ... `ctx.save(fig)` (the footer and page number are
added there), and register it in `SECTIONS` in `src/ppgwb/report/sections/__init__.py`.
