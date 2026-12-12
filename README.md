<div align="center">

# 🌫️ AeroSense

### Real-Time Air Quality Monitoring & Forecasting with Edge Sensors + Hybrid ML/DL

[![Platform: ESP32](https://img.shields.io/badge/Platform-ESP32-000000?logo=espressif&logoColor=white)](https://www.espressif.com/)
[![Firmware: Arduino](https://img.shields.io/badge/Firmware-Arduino-00979D?logo=arduino&logoColor=white)](https://www.arduino.cc/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-LSTM-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Classifier-189FDD)](https://xgboost.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: Proprietary](https://img.shields.io/badge/License-Proprietary%20(View--Only)-red)](LICENSE)
[![Status: Complete](https://img.shields.io/badge/Status-Complete-success)]()

</div>

---

## 📖 Overview

**AeroSense** is an end-to-end air quality monitoring system that reads live
environmental data from a low-cost ESP32 sensor array, classifies the **current
air quality level** with an **XGBoost** model, and **forecasts the near-future
trend** with an **LSTM** neural network — all visualised on a real-time desktop
dashboard with a live AQI gauge, history chart, and 30-minute forecast.

<div align="center">
  <img src="docs/images/dashboard-1.png" alt="AeroSense dashboard" width="80%">
</div>

## ✨ Features

- 🛰️ **13 output values from three sensors** — temperature and humidity (DHT22); CO₂, NH₃, NOₓ, alcohol, benzene, toluene, smoke and raw MQ-135 values derived from the single MQ-135 sensor; dust, and PM2.5 and PM10 derived from it (GP2Y1014). See [Data notes](#-data-notes).
- 🧠 **Hybrid intelligence** — XGBoost for instant classification + LSTM for sequential forecasting.
- 📊 **Live dashboard** — real-time sensor readouts, AQI gauge, history plot, and a 30-minute forecast band (Tkinter + Matplotlib).
- 🌐 **On-device web server** — the ESP32 also serves a local web page for browser-based monitoring over WiFi.
- 📈 **US-EPA-style AQI** — AQI computed from PM2.5 with the standard breakpoint table.
- 🗂️ **Reproducible ML** — single training script regenerates every model artifact.

## 🏗️ System Architecture

<div align="center">
  <img src="docs/images/architecture.png" alt="System architecture" width="75%">
</div>

```
[ Sensors ] --> [ ESP32 firmware ] --(USB serial / WiFi)--> [ Python dashboard ]
                                                                  |
                                                   +--------------+--------------+
                                                   |                             |
                                            [ XGBoost ]                     [ LSTM ]
                                          current level                 forecast trend
```

## 🔌 Hardware

| Component        | Purpose                                   |
| ---------------- | ----------------------------------------- |
| ESP32-S3         | Microcontroller + on-board WiFi web server |
| DHT22            | Temperature & humidity                    |
| MQ-135           | Metal-oxide gas sensor (one sensing resistance); the firmware converts it into seven indicative gas values with generic datasheet curves, not calibrated concentrations |
| GP2Y1014 (dust)  | Optical dust sensing; the firmware reports PM2.5 and PM10 as fixed multiples (0.65 and 1.35) of the dust value |

<div align="center">
  <img src="docs/images/hardware-setup.jpg" alt="Hardware setup" width="48%">
  <img src="docs/images/sensors.jpg" alt="Sensors" width="48%">
</div>

## 📁 Repository Structure

```
AEROSENSE/
├── src/
│   ├── dashboard.py          # Real-time Tkinter dashboard (inference + forecast)
│   └── train_model.py        # XGBoost + LSTM training pipeline
├── firmware/
│   ├── AeroSense_Firmware/   # Main ESP32 sketch (sensors + WiFi web server; later version)
│   ├── AeroSense_Recording_Firmware/ # Version that recorded the dataset
│   └── sensor_calibration/   # Sensor calibration sketch
├── models/                   # Trained artifacts (.pkl / .h5)
├── reanalysis/               # Leakage-free re-analysis of the recorded data, serial log, benchmark
├── data/
│   └── Sensor_Dataset.csv    # Dataset, 24,269 rows (see Data notes)
├── docs/
│   ├── images/               # Diagrams, screenshots, photos
│   └── report/               # Full project report
├── requirements.txt
├── LICENSE
└── README.md
```

## 🚀 Getting Started

### 1. Flash the firmware

1. Open `firmware/AeroSense_Firmware/AeroSense_Firmware.ino` in the Arduino IDE.
2. Install board support for **ESP32** and the **DHT sensor** library.
3. Set your network credentials at the top of the sketch:
   ```cpp
   const char* WIFI_SSID     = "YOUR_WIFI_SSID";
   const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
   ```
4. Select your ESP32 board + port and upload. The device streams a 13-value CSV
   line over serial at **115200 baud** and serves a live page at its IP address.

### 2. Set up the Python environment

```bash
pip install -r requirements.txt
```

### 3. Run the dashboard

Edit the serial port near the top of [`src/dashboard.py`](src/dashboard.py):

```python
PORT = "COM7"   # change to your ESP32's serial port (e.g. /dev/ttyUSB0)
```

Then launch (run from the repository root):

```bash
python src/dashboard.py
```

### 4. (Optional) Retrain the models

```bash
python src/train_model.py
```

This reads `data/Sensor_Dataset.csv` and regenerates every artifact in `models/`.

## 🧠 Machine Learning

The dataset contains **~24,000** labelled samples across **13 features** and **7
air-quality classes**: `Good`, `Moderate`, `Unhealthy for Sensitive Groups`,
`Unhealthy`, `Very Unhealthy`, `Hazardous`, and `Severe`.

| Model    | Task                         | Role in dashboard                |
| -------- | ---------------------------- | -------------------------------- |
| XGBoost  | Multi-class classification   | Current air-quality level        |
| LSTM     | Sequential forecasting       | Next-reading / trend forecast    |

<div align="center">
  <img src="docs/images/xgboost-metrics.png" alt="XGBoost metrics" width="45%">
  <img src="docs/images/lstm-metrics.png" alt="LSTM metrics" width="45%">
  <br>
  <img src="docs/images/feature-importance.png" alt="Feature importance" width="45%">
  <img src="docs/images/label-distribution.png" alt="Label distribution" width="45%">
</div>

## 📌 Data notes

- **Recorded readings.** Rows 1–7,864 of `data/Sensor_Dataset.csv` are the readings of the device in recording order
  (about one reading per second; no timestamps or session information were logged). They were recorded with
  [`firmware/AeroSense_Recording_Firmware`](firmware/AeroSense_Recording_Firmware/AeroSense_Recording_Firmware.ino);
  `firmware/AeroSense_Firmware` is a later version (different dust conversion, pulsed LED) that did not record them.
- **Synthetic rows.** The remaining rows are not additional recordings: 16,237 were generated by oversampling
  (SMOTE) to balance the classes and can be recognised by having more decimals than the firmware prints, and 168
  repeat recorded rows. Use only rows 1–7,864 to evaluate models, and keep their time order (for example blocked or
  chronological splits); random splits of these autocorrelated readings overstate performance.
- **Derived columns.** PM2.5 and PM10 are fixed multiples of the dust value, and the seven gas columns are
  transformations of one MQ-135 resistance ratio. No reference instrument was used, so none of the values are
  calibrated concentrations.
- **Labels.** `Air_Quality_Level` was assigned by the recording firmware from the readings themselves (PM2.5
  categories with the U.S. EPA breakpoints in force before 2024, an extra `Severe` class above 350.4, and heuristic
  gas scores), so it is a function of the input columns.
- The metrics images above were computed with random train/test splits of the full file, including the synthetic
  rows, and overstate the performance on new data.
- [`reanalysis/`](reanalysis/) contains a leakage-free evaluation of the recorded rows (blocked cross-validation
  against persistence), the original serial log of the recording, the checks that link it to the dataset and the
  firmware, and an on-device benchmark of an int8 network on the ESP32-S3.

## 📄 Documentation

The original project report is available in
[`docs/report/AeroSense_Report.docx`](docs/report/AeroSense_Report.docx).
It was written before the data notes above; where they differ (sensor list, Arduino UNO, accuracy figures), the
data notes and the firmware in this repository apply. The particulate sensor is the GP2Y1014, and the node uses
only the ESP32-S3 board.

## 👤 Author

**Sahaj Sinha**
📧 sahajsinha2310@gmail.com

## 📜 License

This project is released under a **proprietary, view-only license** —
all rights reserved. You may view the source for reference only; copying,
modification, redistribution, and reuse are **not permitted** without prior
written permission. See [LICENSE](LICENSE) for full terms.

© 2025 Sahaj Sinha. All rights reserved.
