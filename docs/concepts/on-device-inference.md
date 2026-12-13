# On-device inference (concept sketch)

> Experimental, personal research direction — **not** a medical device and not for diagnosis.
> This page records how a trained model *could* run on a wearable; it is not a product plan.

The idea: a Bluetooth-capable, hackable smartwatch pulls raw PPG from the wrist band, runs a
model that was trained offline here, and shows the derived `sys` / `dia` of the **last**
measurement. Everything runs on the devices, no network connection needed.

## The pipeline, end to end

```
[ band ] --BLE--> [ watch ] --features--> [ model ] --> [ display ]
 raw PPG           central       C/JS        Ridge        last sys/dia
```

1. **Read (BLE central).** The watch connects to the band as a BLE *central*, performs the
   band's pairing/auth handshake, and reads the most recent stored recording (the same bytes our
   `devices/hilo_band` reader gets). This is the hardest part to port — it reimplements the auth +
   notification logic, not just "read a characteristic".
2. **Standardize.** Convert the raw frames to the `PPGRecord` convention: known sampling rate,
   pulse peaks pointing up, per-channel. Any device-specific inversion/scaling happens here.
3. **Extract features.** Reproduce the `features/` pipeline on-device: band-pass filter → beat
   detection → timing + morphology + quality. The feature **order must match** `FEATURE_KEYS`
   exactly, or the weights line up with the wrong inputs.
4. **Infer.** Apply the portable model to the feature vector → a **residual** (deviation over the
   personal baseline). Add the personal offset back → absolute mmHg.
5. **Display.** Show the last measurement's `sys` / `dia`, clearly marked *experimental*. No
   alarms, no thresholds, no trend colouring (keeps it a readout, not a medical signal).

## Which model runs on-device

- **Now: the Ridge base** (`models/base/ridge_{sys,dia}.json`). Inference is a dot product over
  ~42 standardized features — trivial for any microcontroller. This is exactly why the portable
  Ridge format exists: it ships as weights, with no training data attached.
- **Later: a small MLP** via TFLite-Micro (ESP32-S3) or the Bangle's TF support, *if* it beats
  Ridge offline. The MoE favourite (KRR + random forest) is instance/tree based and awkward to
  embed; it stays an **offline** analysis model, not an on-device one.
- The **personal offset** is a tiny per-user constant (median of a resting calibration window) —
  stored on the watch, never baked into the shared weights.

## The contract between Python and the device

Because the feature code gets reimplemented (C/C++ for ESP32, JS for the Bangle), the two
implementations must agree numerically. The bridge is a set of **reference test vectors**:

- a fixed raw-PPG input → the expected feature values and the expected prediction;
- committed here, checked in CI for the Python side, and used as the acceptance test for any port.

Without these, a subtle filter or beat-detection difference silently shifts every prediction.

## Hardware is not decided yet

The sketch is deliberately hardware-agnostic. The two candidates trade off differently:

| | Bangle.js v2 (nRF52840) | ESP32-S3 watch (e.g. T-Watch) |
|---|---|---|
| Battery life | **long** (days/weeks), transflective display | shorter; AMOLED + GNSS draw more |
| Water resistance / finished watch | **better**, turnkey, app loader | more a dev board in watch form |
| Compute headroom | modest (64 MHz) | **high** (240 MHz, PSRAM), room for MLP/TFLite |
| Other uses (e.g. jogging GNSS) | limited | **GNSS, more sensors, bigger ecosystem** |
| Port language | JavaScript (Espruino) | C/C++ (Arduino / ESP-IDF) |

Battery and water resistance favour the Bangle for all-day wear; compute, GNSS and
multi-purpose use favour the ESP32-S3. The decision can wait until the model side is settled —
the portable-model + reference-vector bridge is the same either way.
