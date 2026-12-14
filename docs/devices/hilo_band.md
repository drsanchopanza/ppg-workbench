# Hilo band

Wrist-worn PPG device (formerly sold as Aktiia). The reader fetches the raw 30-second PPG
recordings directly over Bluetooth Low Energy. Trademarks: see
[THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md); this project is not affiliated with the
manufacturer.

> Experimental. Based on the observed behaviour of firmware G1-3.x; may break with any firmware
> update.

## What is read

- One recording = 30 s PPG, 100 Hz, 3000 samples, 24-bit signed, **inverted** (pulse peaks point
  down; the adapter flips them).
- Start time as Unix time (UTC).
- Several header and trailer fields of unknown meaning are kept in `RawRecording.meta`.

## Protocol

Raw data arrives as notifications on characteristic `a6b41002-003d-4e65-9208-08f4db958863`:

```
packet  = [seq u16 BE, bit 15 = start of measurement][len u8][payload]
payload of one measurement, concatenated (9023 bytes):
  0..3   Unix time u32 BE        6..7   sampling rate u16 BE (100)
  4..5   unknown u16 (usually 11) 8      unknown (2)       9  unknown (10..18)
  10..   3000 × int24 BE samples  rest   13-byte trailer (unknown)
end of transfer: 93 ce 58 0d de
```

Parser: `ppgwb.devices.hilo_band.protocol` (pure, unit-tested).

## Read-only behaviour

"The app" below always means the **official Hilo smartphone app** from the manufacturer, not
anything in this repository.

- **Syncing with the Hilo app empties the band.** After the app has synchronized, the
  recordings are gone from the band and this tool can no longer read them.
- **This reader never deletes anything by default.** It does not acknowledge a transfer, so the
  band keeps every recording and the Hilo app still receives it later. (The only exception is
  the explicit opt-in [`--delete-after-read`](#delete-after-reading-opt-in-experimental), meant
  for people who do not use the Hilo app.)
- Consequence: until the Hilo app has synchronized, every read delivers the same recordings
  again. That is harmless - the store deduplicates them by start time.

So, to capture raw data, read **before** the Hilo app synchronizes. The easy way: switch off
Bluetooth on the phone, read with `ppgwb read hilo_band`, then switch it back on and let the app
sync as usual.

## Prerequisites

- The band must be **paired** with the computer once (see [Pairing](#pairing) below).
- Linux with BlueZ and a running `bluetoothd` (other platforms supported by `bleak` may work,
  untested).
- Switch off Bluetooth on the phone while reading: the band talks to one central at a time,
  and the Hilo app would otherwise sync - and delete - the recordings first.
- Install the BLE extra: `pip install -e ".[ble]"`.

## Pairing

A band only returns data to an authorized central. Pairing does this once for **your own**
band and **your own** Hilo account – the authorization the band requires before it shares data.
It is an interoperability step so you can read your own data; it does
not bypass anyone else's access and gives no access to other people's devices or data.

### Finding the band's address

Every Bluetooth device has an address (`AA:BB:CC:DD:EE:FF`). You do not need to know it in
advance - let the tool find it:

```bash
pip install -e ".[ble]"        # needs bleak and dbus-fast (Linux/BlueZ)
ppgwb scan                     # passive scan, ~15 s; lists supported devices nearby
```

```
device       address              rssi  name
hilo_band    AA:BB:CC:DD:EE:FF     -62  AKTIIA P…
```

- The band is recognized by the raw-data service it advertises (`a6b41001-…`), or else by its
  name, which starts with `AKTIIA P`. The rest of that name is a device identifier: do not post
  it (or the address) in issues.
- It only advertises while it is **not connected to the phone**: switch off Bluetooth on the
  phone first. If nothing shows up, move closer and scan again (`--timeout 30`).
- Several bands nearby? The `rssi` column helps: the value closest to 0 is the nearest one.

### Pairing

```bash
ppgwb pair hilo_band --account you@example.org                            # scans if needed
ppgwb pair hilo_band --address AA:BB:CC:DD:EE:FF --account you@example.org  # explicit
```

Without `--address` (and without one in the config), `pair` scans by itself and uses the band if
exactly one is in range.

- Band in range and advertising, Bluetooth on the phone switched off.
- `--account` is your Hilo account e-mail. It is used **only locally**, to compute the user
  hash the band expects. It is not stored and not sent anywhere else.
- The Just-Works confirmation (the "Pair?" prompt you would tap on a phone) is auto-accepted
  by a temporary BlueZ agent.

Handshake, then a standard LE Secure Connections pairing:

1. write `0x4B` + SHA-256(account e-mail) to `3a350002-…`
2. read back a 16-byte token (only returned for the matching account)
3. write `0x4C` + 6 bytes derived from SHA-256(manufacturer + serial + token)
4. BLE pairing

After pairing, store the address in `~/.config/ppgwb/config.toml` so you can omit `--address`:

```toml
[devices.hilo_band]
address = "AA:BB:CC:DD:EE:FF"
```

Keep that file out of version control: a device address identifies your hardware.

## Usage

### Fetch stored recordings (`--mode stored`, default)

The band records automatically, about every 30 minutes when the arm is still. This fetches
all recordings currently on the band, read-only:

```bash
ppgwb read hilo_band
ppgwb list -n 10
```

Run it **before** the official Hilo app on your phone synchronizes, because that sync deletes
the recordings from the band (see [Read-only behaviour](#read-only-behaviour)). Until then, every
read delivers the same recordings again; the store keeps each one only once.

### Battery level

Every connection reads the band's battery level (standard Bluetooth battery service) and
stores it with the time, as do `ppgwb session` and `ppgwb measure` for the cuff. To see the
history and the drain per day:

```bash
ppgwb battery                    # all devices
ppgwb battery --device hilo_band --days 7
```

The drain shown is between two readings at least an hour apart; a rise (charging) starts a
new segment.

### Delete after reading (opt-in, experimental)

If you do **not** use the official Hilo app, nothing ever removes recordings from the band, and
its memory fills up. For that case only:

```bash
ppgwb read hilo_band --delete-after-read
```

> **Do not combine this with the Hilo app.** Deleted recordings never reach the app or the Hilo
> cloud, so you get no Hilo values for them. Deleting cannot be undone.

It asks you to type `delete` (or pass `--yes`) and then deletes **only** when all of this holds,
within the same Bluetooth connection:

1. the transfer finished with the end marker and no recording has missing packets;
2. exactly as many packets arrived as the band announced, and no new data appeared meanwhile;
3. every recording was written to the store and read back identical.

If any check fails, it says why and deletes nothing. The delete command is the acknowledge
`cafe` on the raw data characteristic.

**Status:** verified on one band with firmware G1-3.x: after a complete transfer the band
reported 0 recordings, and its context data (see below) was left untouched. Still experimental:
tested on a single device only.

### Context data (`--context`, experimental)

Besides the PPG recordings the band stores context data: activity, steps and sleep per
10-minute window. It is fetched and stored raw, and decoded on demand:

```bash
ppgwb read hilo_band --context          # fetch and store the raw packets
ppgwb context --from 2020-01-01         # one line per 10-minute window
ppgwb context --daily                   # one line per day with totals
ppgwb context --csv out/context.csv     # all windows, including the unknown fields
```

Example (a 35-minute run):

```
window end         walk    run  other  sleep  still  light    mod    int   rest    chg
2020-01-01 14:56    120      9     12      0    358    202     32      2    358      0
2020-01-01 15:06    101   1295      0      0      0     45     41    514      0      0
2020-01-01 15:16      0   1498      0      0      0      0      0    600      0      0
2020-01-01 15:26      0   1484      0      0      0      0      0    600      0      0
2020-01-01 15:36    204    906      0      0     51     83    108    358     51      0
```

Example (band taken off, then charged, then worn again):

```
window end         walk    run  other  sleep  still  light    mod    int   rest    chg
2020-01-02 10:06      8      0      0      0    569     30      1      0    569      0
2020-01-02 10:16      0      0      0    402    600      0      0      0    198      0
                  ... window grid shifted (e.g. charging started)
2020-01-02 10:31      0      0      0      0      0      0      0      0      0    600
2020-01-02 10:41      0      0      0      0      0      0      0      0      0    600
2020-01-02 10:51      0      0      0      0      0      0      0      0      0    600
2020-01-02 11:01      0      0      0      0    299     24      0      0    299      0
```

What the columns mean, as far as known:

| Column | Meaning | Confidence |
|---|---|---|
| window end | end of the 10-minute window | high |
| `walk`, `run` | steps counted while walking / running | high (timed walk and run) |
| `other` | a third step counter, counting while walking; part of the step total | medium (daily totals) |
| `sleep` | seconds of the window classified as sleep | high (night's sleep) |
| `still`, `light`, `mod`, `int` | seconds per activity level; `still` includes sleep; all zero while charging | medium |
| `rest` | seconds awake at rest | medium (one charging cycle) |
| `chg` | seconds on the charger | medium (one charging cycle) |
| `unknown_*` (CSV only) | further raw values whose meaning is not known | - |

`sleep`, `rest`, `chg` and the band's own split into three activity levels (CSV:
`unknown_state_2` to `unknown_state_4`) add up to the length of the window.

- Read-only: the band is asked only for the number of packets and for the packets themselves;
  the data stays on the band. Every read delivers it again; the store keeps each packet once.
- As with the recordings, read it before the Hilo app synchronizes.
- `--delete-after-read` does not touch it.
- The band writes the data in blocks, so the latest windows can take up to about an hour to
  appear. Windows the band did not record are shown as missing; this was seen after several
  connections in a short time, so avoid polling the band frequently.
- There is no "not worn" flag: a band lying still off the wrist is counted as `sleep` after
  about ten minutes. Use `chg` to exclude charging, and the PPG signal itself to tell whether
  the band was worn.
- When charging starts, the band starts a new window grid; the few minutes before it are not
  recorded, and of the last charging window only the part after unplugging is counted.
- `--daily` adds up the band's own counters. Other software may derive different totals from
  the same data, for example while running.
- The field meanings were inferred on one band (firmware G1-3.x) from a night's sleep, a timed
  walk, a timed run and one charging cycle. Decoding code: `ppgwb.devices.hilo_band.context`.

### Trigger a measurement (`--mode triggered`)

Starts a 30 s measurement immediately and fetches the result:

```bash
ppgwb read hilo_band --mode triggered --part 1 --count 3 --pause 30
```

| Option | Meaning |
|---|---|
| `--part 1` | One recording, one channel. |
| `--part 2` | One recording with two channels (same start time). |
| `--count`, `--pause` | Repeat with a pause in seconds in between. |

Keep the arm still. On motion the band reports a disturbance (status `04`/`05`) and restarts;
the count is stored in the recording's metadata (`n_disturbances`), together with the full
status timeline.

How it works: notifications on `dd890004-…` (part 1) or `dd890005-…` (part 2) start the
measurement; status `02` means done. Only then are notifications on the raw data
characteristic enabled – enabled earlier, the band sends nothing. Triggering does **not** change
the calibration of the band.

### Export

```bash
ppgwb export hilo_band:stored:<unix time> out/rec          # PPGRecord: out/rec.npz + .json
ppgwb export hilo_band:stored:<unix time> out/rec --format csv
```

Exports are standardized (inverted so pulse peaks point up). Record ids are
`hilo_band:<stored|triggered>:<unix start time>`.

### From Python

```python
import asyncio
from ppgwb.devices import get
from ppgwb.io import RawStore
from ppgwb.standardize import to_record

raws = asyncio.run(get("hilo_band")().read(address="AA:BB:CC:DD:EE:FF", log=print))
with RawStore() as store:
    store.add(raws)
records = [to_record(r) for r in raws]
```

## Safety of the reader

By default the reader only reads characteristics and switches notifications on and off. It
writes the acknowledge/delete command only with the explicit `--delete-after-read` opt-in (see
above), and it never writes the firmware-update characteristic. The tests use a fake client that
fails on any write for every default code path, and check the order "store, verify, then
delete" for the opt-in.

## Known limitations

- Context data: some fields are still unknown, and the known ones rest on observations of one band.
- Recordings started with `--mode triggered` are not kept in the band's memory; only the
  automatic recordings are, so only those are affected by `--delete-after-read`.
- Recordings with missing packets are marked `quality["complete"] = False`.
