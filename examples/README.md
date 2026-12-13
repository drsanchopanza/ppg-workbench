# Examples

## Bundled dataset (`data/`)

A tiny, de-identified sample (8 band recordings + paired cuff values) so you can run the whole
chain without any hardware. See [data/datasheet.md](data/datasheet.md). It is a demo, not a
dataset release or a basis for any health claim.

## Run it

```bash
pip install -e ".[ml]"
python examples/run_example.py
```

With `--references examples/data/references.csv` the reference values come from a CSV file in
the format of `ppgwb import-references` (see [docs/reference-values.md](../docs/reference-values.md));
its last row is an average over the whole period, which is stored but never paired.

This loads the records, pairs them with the cuff references by time, extracts features, and
cross-validates the default models (time-blocked). With 8 single-subject pairs the numbers are
only a smoke test of the pipeline, not a validation.

## Adding your own example data

`tools/extract_sample.py` builds a de-identified sample from a local `hilo.sqlite`
(your private database, not in this repo):

```bash
python examples/tools/extract_sample.py <hilo.sqlite> examples/data --max 8
```

It shifts timestamps to a neutral epoch and drops serials, firmware and raw header fields.
Never commit raw recordings, account e-mails or device serial numbers.
