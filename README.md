<div align="center">

# AeroSense

### A low-cost IoT air-quality sensing prototype and a leakage-free re-evaluation of its recorded data

[![Board: ESP32-S3](https://img.shields.io/badge/Board-ESP32--S3-000000?logo=espressif&logoColor=white)](https://www.espressif.com/)
[![Firmware: Arduino](https://img.shields.io/badge/Firmware-Arduino-00979D?logo=arduino&logoColor=white)](https://www.arduino.cc/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow Lite Micro](https://img.shields.io/badge/TensorFlow%20Lite%20Micro-int8-FF6F00?logo=tensorflow&logoColor=white)](https://github.com/tensorflow/tflite-micro)
[![Code: MIT](https://img.shields.io/badge/Re--analysis%20code-MIT-green)](reanalysis/LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/Data-CC%20BY%204.0-green)](data/LICENSE)

</div>

---

## Overview

AeroSense is a breadboard prototype of an air-quality node: an ESP32-S3 board reads an optical dust sensor
(GP2Y1014AU0F), a metal-oxide gas sensor (MQ-135) and a temperature/humidity sensor (DHT22) about once per second,
prints the readings over USB serial and serves them on a local web page.

This repository holds the prototype's firmware and recorded data, and a **leakage-free re-evaluation** of that data.
The re-evaluation replaces the results reported for the original application:

- **The outputs are not calibrated concentrations.** The PM2.5 and PM10 values are fixed multiples of one dust
  signal, and the seven gas values are transformations of one MQ-135 resistance ratio. No reference instrument was
  operated beside the node.
- **The categories are nominal.** Air-quality categories are assigned to the uncalibrated PM2.5-equivalent signal
  with the 2024 U.S. EPA breakpoints. They are not a certified Air Quality Index (AQI).
- **Most rows of the dataset were not recorded by the node.** Only rows 1–7,864 of the dataset are the recorded
  series; the rest are oversampled (SMOTE) rows or copies.
- **The earlier accuracy of about 98% is withdrawn.** It came from oversampling before splitting, random splits of
  autocorrelated readings and labels computed from the inputs.
- **Evaluated without leakage, no learned model forecasts better than persistence.** Under blocked chronological
  cross-validation, no learned model forecast the category detectably better than persistence ("the category stays
  as it is") at horizons of 10–300 s.

The materials from the original application (dashboard, trained models, report and figures) are kept for the record
and marked as legacy; see [Original application (legacy)](#original-application-legacy).

## Hardware

| Component | Connection | What it provides |
|---|---|---|
| ESP32-S3 development board (ESP32-S3-WROOM camera board; camera not used) | — | Acquisition, firmware conversions, serial output and Wi-Fi web page |
| Sharp GP2Y1014AU0F optical dust sensor | analog output → GPIO5 | One dust signal (uncalibrated) |
| MQ-135 gas sensor module | analog output → GPIO6 | One sensing-resistance ratio Rs/R0 (not specific to any gas) |
| DHT22 | data → GPIO8 | Temperature and relative humidity |

The parts are wired on a breadboard inside a transparent, ventilated enclosure. The complete prototype is no longer
available. Its ESP32-S3 board still exists and was used for the on-device benchmark below.

<div align="center">
  <img src="docs/images/hardware-setup.jpg" alt="Prototype on a breadboard" width="48%">
  <img src="docs/images/sensors.jpg" alt="Sensors of the prototype" width="48%">
</div>

## What the node measures

The firmware prints 13 values per reading. They come from **three sensors** and carry **four independent
quantities**:

| Columns of the dataset | Origin | Independent quantity |
|---|---|---|
| `Dust`, `PM2.5`, `PM10` | `PM2.5 = 0.65 × Dust`, `PM10 = 1.35 × Dust`; `Dust` is the baseline-subtracted dust-sensor voltage times a fixed factor | dust signal |
| `CO2_ppm`, `NH3_ppm`, `NOX_ppm`, `Alcohol_ppm`, `Benzene_ppm`, `Toluene_ppm`, `Smoke_ppm`, `MQ135_ppm_raw` | generic datasheet power laws of the same ratio Rs/R0; `MQ135_ppm_raw` repeats `CO2_ppm` | MQ-135 ratio |
| `Temperature` | DHT22 | temperature |
| `Humidity` | DHT22 | relative humidity |

The gas values are indicative transformations, not concentrations of individual gases. The median "CO2" value in
the recorded series is about 1 ppm, far below the roughly 420 ppm of ambient air. The firmware details (conversion
factor, baseline, LED pulsing, R0) differ between versions; see [firmware/README.md](firmware/README.md).

## Data

| File | Content |
|---|---|
| [`data/Sensor_Dataset.csv`](data/Sensor_Dataset.csv) | Dataset of the original application, 24,269 rows. **Rows 1–7,864 are the recorded series** (about one reading per second, about 131 min, no timestamps). The other rows are 16,237 SMOTE rows and 168 copies of recorded rows. |
| [`reanalysis/data/raw_dataset.csv`](reanalysis/data/raw_dataset.csv) | Original serial log of the recording (16 November 2025; 7,865 readings). Readings 2–7,865 equal rows 1–7,864 of the dataset. |
| [`firmware/AeroSense_Recording_Firmware/`](firmware/AeroSense_Recording_Firmware/AeroSense_Recording_Firmware.ino) | The firmware version that wrote the serial log. Wi-Fi credentials are replaced by placeholders. |

[data/README.md](data/README.md) describes every column, how the oversampled rows are identified, and the
`Air_Quality_Level` labels. Those labels were assigned by the firmware with the pre-2024 breakpoints, an extra
"Severe" class and gas scores, so they are a function of the input columns.

Under the 2024 EPA breakpoints, the recorded series has these nominal category counts: Good 6,974, Moderate 80,
Unhealthy for Sensitive Groups (USG) 28, Unhealthy 47, Very Unhealthy 34, Hazardous 701. The elevated readings form
11 runs at or above USG, which were induced deliberately with smoke and chemical vapors.

## Re-analysis

All scripts and results are in [`reanalysis/`](reanalysis/), which has its own [README](reanalysis/README.md).

**Method.** The analysis uses only the recorded series, labelled per reading with the 2024 EPA PM2.5 breakpoints as
nominal categories. It forecasts the category 10, 30, 60 and 300 s ahead from the preceding 60 readings, with three
feature sets: dust only; dust, temperature and humidity; all channels.

- Models: logistic regression, random forest, XGBoost, an LSTM and an MLP (float32 and int8).
- Baseline: persistence.
- Validation: blocked 5-fold cross-validation over contiguous 600-reading blocks with purge gaps. Scaling and class
  weights are fitted on the training blocks only, and no oversampling is used.
- Uncertainty: macro-F1 with 95% block-bootstrap confidence intervals (2,000 resamples), and paired differences
  from persistence.

**Inflation by the previous protocol** (XGBoost; macro-F1):

| Variant | Macro-F1 |
|---|---|
| L1: previous protocol (all rows incl. oversampled, previous labels, stratified random 80/20 split) | 0.98 |
| L2: recorded rows only, random split, previous labels | 0.88 |
| L3: recorded rows, random split, current EPA category (a function of the PM2.5 input) | 0.92 |
| L4: forecast 60 s ahead, random split of windows | 0.78 |
| L5: as L4, SMOTE applied before the split | 1.00 |
| Blocked cross-validation, forecast 60 s ahead, all channels | 0.18 [0.15, 0.20] |
| Persistence, 60 s ahead | 0.26 [0.23, 0.28] |

**Leakage-free forecasts** (macro-F1 [95% CI]; 14 learned-model configurations per horizon):

| Horizon | Persistence | XGBoost, all channels | Best learned model (point estimate) | Learned models significantly better / worse / not distinguishable |
|---|---|---|---|---|
| 10 s | 0.34 [0.31, 0.37] | 0.32 [0.29, 0.36] | 0.37 (XGBoost, dust only, unweighted) | 0 / 8 / 6 |
| 30 s | 0.29 [0.26, 0.31] | 0.22 [0.17, 0.25] | 0.29 (XGBoost, dust only, unweighted) | 0 / 12 / 2 |
| 60 s | 0.26 [0.23, 0.28] | 0.18 [0.15, 0.20] | 0.23 (logistic regression, dust only) | 0 / 13 / 1 |
| 300 s | 0.19 [0.15, 0.25] | 0.15 [0.14, 0.16] | 0.16 (XGBoost, all channels, unweighted) | 0 / 5 / 9 |

"Significantly" means that the 95% interval of the paired difference from persistence excludes zero. Some point
estimates at 10 s are above persistence, but none is detectably better. Adding the MQ-135 ratio to the other
channels did not change macro-F1 detectably for any model at any horizon. Adding temperature and humidity to the
dust features lowered it in 7 and raised it in 2 of 12 model–horizon comparisons (the rises were +0.02 at 300 s).
All values are in
[`reanalysis/results/table_forecast_blocked_cv.csv`](reanalysis/results/table_forecast_blocked_cv.csv) and
[`reanalysis/results/results.json`](reanalysis/results/results.json).

<div align="center">
  <img src="reanalysis/results/fig_inflation.png" alt="Macro-F1 under the previous protocol, leaky variants and blocked cross-validation" width="80%">
  <br>
  <sub>Leaky variants L1, L2, L5 and L4 (grey, from left) against blocked cross-validation (blue: XGBoost; black: persistence). L3 is in the table above.</sub>
  <br><br>
  <img src="reanalysis/results/fig_horizon.png" alt="Macro-F1 against forecast horizon" width="70%">
</div>

**Dependence on the unknown calibration.** The comparison with persistence was repeated under seven calibrations of
the dust signal: scale factors 0.1, 0.5, 1, 2 and 10, and backgrounds of 5 and 10 µg/m³. These are assumed
scenarios, not measured calibrations. In none of them did a learned model forecast detectably better than
persistence. See [`reanalysis/results/sensitivity.json`](reanalysis/results/sensitivity.json).

## int8 network on the ESP32-S3

An int8 MLP for the 60-s forecast (all channels) was compiled with TensorFlow Lite Micro and run on the prototype's
ESP32-S3 board:

| Quantity | Value |
|---|---|
| Parameters / model size | 590 / 3,928 bytes ([`mlp_int8.tflite`](reanalysis/results/mlp_int8.tflite)) |
| Flash / static RAM increase (compiled, incl. 8,192-byte arena) | 63.6 kB / 8.4 kB ([`footprint.json`](reanalysis/results/footprint.json)) |
| Inference time, median (99th percentile) | 0.39 ms (0.41 ms) at 240 MHz, 2,560 timed inferences |
| Raw 60-s window to category, median (99th percentile) | 0.47 ms (0.49 ms) |
| Tensor arena used; additional stack; heap change | 3,180 bytes; ≤1.4 kB; 0.2 kB (peak RAM about 10 kB) |
| Agreement with the host (256 recorded windows) | outputs identical to the TensorFlow Lite reference kernels in 256 of 256 windows; same category in 256 of 256 |

The benchmark used stored windows, so its times exclude sensor reading and transmission. Full output:
[`device_benchmark.json`](reanalysis/results/device_benchmark.json). Sketch and scripts:
[`reanalysis/device_benchmark/`](reanalysis/device_benchmark/).

## Reproducibility

Each item below was checked by rerunning it in December 2026:

| Item | Check | Result |
|---|---|---|
| `verify_recording_firmware.py` | run from a fresh clone | serial log equals rows 1–7,864 (7,864 of 7,864); the recording firmware's label function reproduces 7,864 of 7,865 logged labels |
| `aerosense_reanalysis.py --no-tf` (all tabular results except the TensorFlow models) | run from a fresh clone | identical to `results/results.json`, except logistic regression (largest difference 0.0037) |
| `calibration_sensitivity.py` | rerun | matched the previous run, except logistic regression (within 0.005) |
| `firmware_footprint/footprint.py` | rerun (arduino-cli, Arduino-ESP32 core 3.3.13) | identical flash and RAM sizes |
| `device_benchmark/make_vectors.py` | run from a fresh clone (TensorFlow 2.19) | byte-identical `test_vectors.h` |
| On-device benchmark | run once on the prototype's ESP32-S3 board | `results/device_benchmark.json`; not repeated on other hardware |

Not rerun: the TensorFlow parts of `aerosense_reanalysis.py` (LSTM, MLP and int8 training). Their results can differ
slightly between machines. XGBoost (`hist`) results depend on the thread count, so `N_JOBS = 8` is fixed in the
scripts (see `thread_count_check.py`). The pinned package versions are in
[`reanalysis/requirements.txt`](reanalysis/requirements.txt), and the commands are in the
[re-analysis README](reanalysis/README.md#how-to-reproduce).

## Repository structure

```
AeroSense/
├── data/
│   ├── Sensor_Dataset.csv          # 24,269 rows; rows 1–7,864 are the recorded series
│   └── README.md                   # column descriptions, provenance, labels
├── firmware/
│   ├── AeroSense_Recording_Firmware/   # version that recorded the data
│   ├── AeroSense_Firmware/             # later version (different dust conversion, pulsed LED)
│   ├── sensor_calibration/             # test sketch (R0 estimated assuming clean air)
│   └── README.md
├── reanalysis/
│   ├── aerosense_reanalysis.py     # provenance, signal checks, labels, leaky variants, blocked CV, int8 model
│   ├── calibration_sensitivity.py  # seven assumed calibrations, noise floor, MQ-135 response
│   ├── verify_recording_firmware.py
│   ├── thread_count_check.py
│   ├── data/                       # dataset copy and original serial log (raw_dataset.csv)
│   ├── firmware_recording/         # recording firmware (credentials removed)
│   ├── firmware_footprint/         # compiled flash/RAM footprint of the int8 model
│   ├── device_benchmark/           # on-device benchmark sketch and scripts
│   ├── results/                    # results.json, tables, figures, int8 model, footprint, benchmark
│   └── requirements.txt
├── src/                            # legacy application (dashboard, training script)
├── models/                         # legacy trained models (see models/README.md)
├── docs/
│   ├── images/                     # photos and screenshots of the prototype and dashboard
│   └── legacy/                     # superseded report and figures (see docs/legacy/README.md)
├── requirements.txt                # dependencies of the legacy application
├── LICENSE
└── README.md
```

## Original application (legacy)

The original application consisted of the following parts. They are kept unchanged for the record:

- [`src/dashboard.py`](src/dashboard.py): a Tkinter dashboard that reads the serial output, shows a category from
  an XGBoost classifier and a forecast from an LSTM, and draws an "AQI" gauge.
- [`src/train_model.py`](src/train_model.py): trains those models.
- [`models/`](models/): the trained models.

The models were trained on all rows, including the oversampled ones, with random splits and with labels computed
from the inputs, so their reported accuracy does not reflect performance on new data
([models/README.md](models/README.md)). The dashboard's "AQI" uses the pre-2024 breakpoints and seven classes on
the uncalibrated signal; it is a nominal indicator, not a certified AQI. The application was not re-tested in this
revision. Its dependencies are in the root [`requirements.txt`](requirements.txt).

<div align="center">
  <img src="docs/images/dashboard-1.png" alt="Legacy dashboard" width="70%">
</div>

The original report and the figures that showed the earlier accuracy figures are in [`docs/legacy/`](docs/legacy/),
with a note on why each is superseded.

## Limitations

- No reference instrument was co-located, so neither the dust signal nor the MQ-135 response can be related to
  concentrations. The categories are nominal, and sensor accuracy could not be assessed.
- The recorded series is short (about 131 min, no timestamps or session information) and contains 11 induced
  episodes.
- The dust baseline followed the signal and restarted at each power-on. The MQ-135 R0 was reset at each start-up.
- The on-device benchmark measures inference on stored windows, not the complete sensing loop.

## Author

**Sahaj Sinha**
📧 sahajsinha2310@gmail.com

## License

| Part | License |
|---|---|
| [`data/`](data/) and [`reanalysis/data/`](reanalysis/data/) (dataset, serial log) | [CC BY 4.0](data/LICENSE) |
| Rest of [`reanalysis/`](reanalysis/) (scripts, sketches, firmware copy, results, int8 model) | [MIT](reanalysis/LICENSE) |
| Everything else (legacy application, other firmware, models, documents, images) | proprietary, view-only ([LICENSE](LICENSE)) |

The data and the re-analysis may be copied, run, modified and redistributed under these licenses, with credit to the
author. For the proprietary parts, copying, modification, redistribution and reuse are not permitted without prior
written permission.

© 2025–2026 Sahaj Sinha.
