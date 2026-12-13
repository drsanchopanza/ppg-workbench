# Hilo cuff

Upper-arm oscillometric cuff. Here it is a **reference device**: its readings are labels for
comparing and training algorithms, nothing more (see [DISCLAIMER.md](../../DISCLAIMER.md)).
Trademarks and affiliation: see [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).

> Experimental. Based on the observed behaviour of the device; may break with firmware updates.

## Protocol

| Characteristic | Access | Meaning |
|---|---|---|
| `a6b40002` | notify | Measurement. **Subscribing starts inflation.** Result: 4 bytes = dia, sys, mean pressure, pulse rate (1 byte each). |
| `a6b40003` | read | Status: `2` = OK; otherwise the first result byte is an error code (2 = motion, 1/3 = measurement error). |
| `2a19`, `2a24`–`2a29` | read | Battery, model, serial, firmware, hardware, manufacturer. |
| `ff01` | – | Firmware update command. **Never written by this package.** |

The reader waits at most 120 s for a result.

## Prerequisites

- Find the cuff's address (`<MAC>` below): switch the cuff on and run `ppgwb scan hilo_cuff`. It
  advertises a name starting with `AKTIIA C` only while it is switched on.
- Pair the cuff with the computer once (otherwise it disconnects after ~2.5 s). With BlueZ:
  `bluetoothctl` → `agent NoInputNoOutput` → `default-agent` → `pair <MAC>` → `trust <MAC>`.
- Install the BLE extra: `pip install -e ".[ble]"`.
- Phone Bluetooth off; cuff in range.

Optionally store the address in `~/.config/ppgwb/config.toml` (keep it out of version control):

```toml
[devices.hilo_cuff]
address = "AA:BB:CC:DD:EE:FF"
```

## Usage

```bash
ppgwb measure hilo_cuff                 # one measurement (asks before inflating)
ppgwb measure hilo_cuff --count 3 --pause 30 --yes
ppgwb list --references                 # show stored reference values
```

Sit still, arm relaxed at heart height, do not talk. `--pause` is the recovery time between
inflations and is at least 10 s. Abort a running measurement with Ctrl-C; the cuff deflates by
itself.

To record a PPG recording and a reference value at the same time, see
[the paired session](../workflows/hilo.md#paired-session).

## From Python

```python
import asyncio
from ppgwb.devices import get
from ppgwb.io import RawStore

refs = asyncio.run(get("hilo_cuff")().read(count=1, log=print))
with RawStore() as store:
    store.add_references(refs)
```

## Safety

Subscribing to the measurement characteristic inflates the cuff, so a measurement is only ever
started after an explicit confirmation (or `--yes`). The firmware-update characteristic is
never written. Wear the cuff on the opposite arm to any PPG device.
