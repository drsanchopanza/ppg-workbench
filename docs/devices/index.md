# Devices

| Name | Kind | Status | Docs |
|---|---|---|---|
| `hilo_band` | ppg | pairing, stored + triggered reading | [hilo_band.md](hilo_band.md) |
| `hilo_cuff` | reference | measurement + device info over BLE | [hilo_cuff.md](hilo_cuff.md) |

## Principles

- **Read-only by default.** Readers never delete data on a device and never change its
  configuration or firmware unless the user explicitly asks for it.
- **Your own devices and data only.** Readers exist for interoperability with hardware you own.
- **Native data first.** A reader returns `RawRecording`s with untouched native values; all
  interpretation happens in the adapter.

## Adding a device

1. Create `src/ppgwb/devices/<name>/` with a `reader.py` containing a subclass of
   `ppgwb.devices.DeviceReader` decorated with `@register` (`name`, `description`, `kind`,
   async `read()`), and import it in `src/ppgwb/devices/__init__.py`.
   Alternatively ship it in a separate package and register it via the entry-point group
   `ppgwb.devices` (see `ppgwb/devices/registry.py`).
2. Keep protocol parsing in a pure module (`protocol.py`, no I/O) so it can be unit-tested
   with recorded packets.
   For a Bluetooth device, also override the classmethod
   `matches_advertisement(name, service_uuids)` so `ppgwb scan` can find it. Prefer an
   advertised service UUID over the device name: names change with rebranding and often embed
   a serial number.
3. Add an adapter `src/ppgwb/standardize/adapters/<name>.py` with
   `to_record(raw: RawRecording) -> PPGRecord`, register it in `ADAPTERS`.
4. Document it in `docs/devices/<name>.md`: what is read, setup, usage, known limitations.
5. Add tests in `tests/` (parser on synthetic packets, adapter polarity / units).
