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

- 🛰️ **13-channel sensing** — temperature, humidity, CO₂, NH₃, NOₓ, alcohol, benzene, toluene, smoke, raw MQ-135, dust, PM2.5 and PM10.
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
| ESP32            | Microcontroller + on-board WiFi web server |
| DHT22            | Temperature & humidity                    |
| MQ-135           | CO₂, NH₃, NOₓ, alcohol, benzene, toluene, smoke (calibrated curves) |
| GP2Y1014 (dust)  | Optical dust / particulate sensing        |
| PM2.5 / PM10     | Particulate matter concentration          |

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
│   ├── AeroSense_Firmware/   # Main ESP32 sketch (sensors + WiFi web server)
│   └── sensor_calibration/   # Sensor calibration sketch
├── models/                   # Trained artifacts (.pkl / .h5)
├── data/
│   └── Sensor_Dataset.csv    # Labelled training dataset (~24k samples)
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

## 📄 Documentation

A detailed write-up of the methodology, calibration, and results is available in
[`docs/report/AeroSense_Report.docx`](docs/report/AeroSense_Report.docx).

## 👤 Author

**Sahaj Sinha**
📧 sahajsinha2310@gmail.com

## 📜 License

This project is released under a **proprietary, view-only license** —
all rights reserved. You may view the source for reference only; copying,
modification, redistribution, and reuse are **not permitted** without prior
written permission. See [LICENSE](LICENSE) for full terms.

© 2025 Sahaj Sinha. All rights reserved.
