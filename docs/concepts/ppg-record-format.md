# PPGRecord format (schema 0.1)

Different PPG devices deliver different resolutions, offsets, amplitudes, polarities and
sampling rates. `PPGRecord` is the single format every later stage works on.

## Fields

| Field | Type | Meaning |
|---|---|---|
| `signal` | float32, shape `(n_channels, n_samples)` | Samples. **Pulse peaks point up.** |
| `fs` | float | Sampling rate in Hz. |
| `t0` | datetime, UTC | Start of the recording. |
| `channels` | list of `ChannelInfo` | Name, wavelength (nm, if known), measurement site. |
| `device` | `DeviceInfo` | Reader name, firmware, native resolution (bits) and sampling rate. |
| `units` | str | `"a.u."` (arbitrary units) unless an adapter can do better. |
| `record_id` | str | Stable id, e.g. `hilo_band:<unix time>`. |
| `subject_id` | str | **Pseudonymous** id. Never a name or e-mail address. |
| `history` | list of str | Every adapter / processing step applied, in order. |
| `quality` | dict | Flags and quality indices (e.g. `complete`, SQI). |
| `meta` | dict | Anything else (free form). |

## Rules

- **Polarity:** adapters invert signals whose pulse peaks point down.
- **Amplitude:** raw amplitudes of different devices are not comparable. Use
  `pipeline.zscore` (or a feature that is amplitude-invariant) before comparing devices.
- **Time:** devices may use local time or UTC; adapters must convert to UTC.
- **No silent changes:** every step that alters the signal appends to `history`.

## Storage

`record.save("path/name")` writes `name.npz` (signal) and `name.json` (all other fields,
human-readable). `PPGRecord.load("path/name")` reads both.
