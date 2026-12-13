# ppg-workbench documentation

> Research software for technical PPG experiments. Not a medical device – see
> [DISCLAIMER.md](../DISCLAIMER.md).

## Pipeline

```
device ──read──▶ RawRecording ──adapter──▶ PPGRecord ──pipeline──▶ PPGRecord (processed)
                 (native units)            (standard format)            │
                                                                       ▼
                                   reference values ──join──▶ features ──▶ models
```

1. **Read** – a device reader (`ppgwb.devices`) fetches data in the device's native form.
2. **Standardize** – a device adapter turns it into a [`PPGRecord`](concepts/ppg-record-format.md):
   fixed polarity, float samples, UTC start time, device metadata.
3. **Process** – generic, device-independent steps ([processing.md](processing.md)).
4. **Features** – beat detection, timing, morphology, quality ([features.md](features.md)).
5. **Models** – baselines, time-aware validation, interpretation ([models.md](models.md)).

## Sections

- [Workflow: Hilo band and cuff](workflows/hilo.md)

- [PPGRecord format](concepts/ppg-record-format.md)
- [Devices](devices/index.md)
- [Processing](processing.md)
- [Features](features.md)
- [Models](models.md)
- [PDF report](report.md)
- [Reference values from other sources (CSV import)](reference-values.md)
- [References](references.md)
