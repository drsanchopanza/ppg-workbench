# Benchmark: cuff agreement

How close do model outputs from 30 s of band PPG come to a cuff reading taken at the same time?
This is the check a user runs to see how well the models fit **them** - here on one subject.

**Method comparison on the stated data only. Not a validation, not for any medical purpose**
(see [DISCLAIMER.md](../../DISCLAIMER.md)).

```bash
pip install -e ".[ml]"
python benchmarks/cuff-agreement/run.py                       # -> results.md, agreement.png
python benchmarks/cuff-agreement/run.py --pdf out/agreement.pdf   # plus a PDF per test recording
```

Results: [results.md](results.md) (generated, do not edit by hand).

## Data (`data/`)

14 band recordings (30 s, 100 Hz, standardized, pulse peaks up), each paired with a cuff reading
taken within 2 minutes, from one subject (`subject-01`) on two days. De-identified: timestamps
are shifted to start at 2020-01-01 (spacing kept, real dates and time of day removed); device
addresses, serials and firmware are dropped. `extract.py` documents how the data was selected
from a local store; it is not needed to run the benchmark.

Each cuff reading has a fixed **role** in `data/references.json`:

| role | readings | used for |
|---|---|---|
| `calibration` | 3 resting readings, day 1 (4 recordings) | the personal offset (median) - nothing else |
| `train` | 6 pairs, day 1 | training the path-A models, fine-tuning the prior |
| `test` | 4 readings, day 2, within 3 minutes | scoring only |

## Models compared

All models predict the deviation from the personal offset; the offset is added back.

- `calibration offset only` - ignores the PPG. The baseline every model has to beat.
- `prior (B)` - the shipped base prior, unchanged. It was fitted on other recordings of the
  same subject (partly from the same days, none of the test recordings), so for this subject it
  is not an independent model.
- `prior (B) + fine-tune` - the prior adapted to the 6 training pairs (alpha 10).
- `A: ...` - every default model, trained on the 6 training pairs only.

## Limits

- One subject, 4 test readings taken within minutes: this shows agreement at one moment, not
  whether a model follows changes in blood pressure, and says nothing about other people.
- If the blood pressure level on the test day differs from the calibration day, every model is
  off by about that difference: the PPG models here change their output only a little. A new
  calibration closer to the test readings would remove that shift - which is exactly what this
  benchmark should show over time.
- Add readings with `ppgwb session --tag check` on other days and re-run `extract.py` and
  `run.py` to grow the test set.
