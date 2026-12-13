# ppg-workbench

Building blocks for technical experiments with **photoplethysmography (PPG)** signals:
reading raw data from devices, bringing it into a common format, extracting features and
training models on them.

> **Not a medical device.** This is a personal, non-commercial research project. It is not
> intended for diagnosis, monitoring or any other medical purpose, and its results have not been
> clinically validated. See [DISCLAIMER.md](DISCLAIMER.md).

## Scope

| Part | Package | What it does |
|---|---|---|
| Device readers | `ppgwb.devices` | Read raw PPG (and reference) data from supported hardware. Pluggable: one sub-package per device. |
| Standardization | `ppgwb.standardize` | Convert device-specific raw data (resolution, polarity, offset, sampling rate) into one common record format, `PPGRecord`. |
| Feature extraction | `ppgwb.features` | Beat detection, timing / variability features, pulse-wave morphology, signal quality. |
| Models | `ppgwb.models` | Baselines and model architectures, time-aware validation, interpretation (permutation importance, partial dependence). |
| Examples & benchmarks | `examples/`, `benchmarks/` | A small curated data sample and reproducible experiments, e.g. [model vs. cuff agreement](benchmarks/cuff-agreement/). |

Supported devices (status: experimental):

- **Hilo band** (wrist-worn PPG, formerly sold as Aktiia) – raw PPG over BLE, read-only.
- **Hilo cuff** – oscillometric reference values over BLE.

The project started with the Hilo band because it gives access to raw PPG, but it is not tied to
one maker. Devices we would like to look at next, if they turn out to be suitable:

- **Bangle.js 2** – an open, programmable watch with its own PPG sensor: a possible second PPG
  source (its sampling rate and raw-data access still need to be checked).
- **Polar Verity Sense** – an optical arm sensor; raw PPG streams over BLE through Polar's
  official SDK, according to the maker at up to 176 Hz.
- **Samsung Galaxy Watch (from Watch4)** – raw PPG through Samsung's official health sensor SDK,
  reportedly at 100 Hz; access conditions for the SDK still need to be checked.
- **ESP32-S3 watches such as the LilyGO T-Watch** – as a wearable display and compute unit that
  reads the band and runs a small model on the wrist, see
  [on-device inference](docs/concepts/on-device-inference.md).

**Contributions welcome:** if you own one of these or another device with accessible raw PPG,
a reader is a self-contained sub-package; nothing else in the pipeline has to change, see
[docs/devices/index.md](docs/devices/index.md#adding-a-device).

## Installation

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"          # core + tests
pip install -e ".[ble,ml,dev]"   # + device readers and model training
```

Requires Python ≥ 3.11.

## Quickstart

```bash
ppgwb devices                    # list registered device readers
ppgwb scan                       # find supported devices nearby and their BLE addresses
ppgwb battery                    # battery level history of your devices
ppgwb context --daily            # steps, activity and sleep from the band (experimental)
ppgwb pair hilo_band --account you@example.org   # one-time pairing of your own band
ppgwb read hilo_band             # fetch recordings from the band (read-only), see docs/devices
ppgwb measure hilo_cuff          # take a cuff reference measurement
ppgwb session --count 3          # paired band + cuff measurements (cuff/band comparison)
ppgwb import-references v.csv    # reference values from any other source, see docs
ppgwb list                       # show stored recordings (--references for reference values)
ppgwb export <record_id> out/rec # standardized PPGRecord (.npz + .json)
ppgwb report out/report.pdf      # PDF report: recordings, features (see docs/report.md)
```

```python
import numpy as np
from ppgwb import PPGRecord
from ppgwb.features.beats import msptdfast

rec = PPGRecord.load("path/to/record")  # .npz + .json, see docs/concepts
peaks, onsets = msptdfast(rec.signal[0], rec.fs)
```

## Documentation

- [Overview](docs/index.md) · [Workflow: Hilo band and cuff](docs/workflows/hilo.md)
- [PPGRecord format](docs/concepts/ppg-record-format.md)
- [Devices](docs/devices/index.md) – [Hilo band](docs/devices/hilo_band.md), [Hilo cuff](docs/devices/hilo_cuff.md)
- [Processing](docs/processing.md) · [Features](docs/features.md) · [Models](docs/models.md)
- [References](docs/references.md)

## Contributing

The goal is a shared workbench: experiment with PPG and improve the models together.

- **Without a device.** Most of the project needs no hardware. Work on standardization,
  features and models using the [example data](examples/) and the device-independent
  [`PPGRecord`](docs/concepts/ppg-record-format.md) format. You can also contribute your own
  standardized records.
- **With your own device.** Read from hardware you own (see [docs/devices](docs/devices/index.md)).
  Readers are read-only by default and are for your own devices and data only. To add a new
  device, follow [docs/devices/index.md](docs/devices/index.md#adding-a-device).

Please never commit personal health data, raw recordings, account e-mails or device serial
numbers. See [DISCLAIMER.md](DISCLAIMER.md).

## Status

Early stage; interfaces will change. Device reading (band, cuff), standardization,
features, quality indices, models and a small example dataset are in place. Contributions and
discussion are welcome via issues.

## License

MIT, see [LICENSE](LICENSE). Third-party code and trademarks: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

This project is not affiliated with, endorsed by, or supported by any device manufacturer or
any company.
