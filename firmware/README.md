# Firmware

| Sketch | Status |
|---|---|
| [`AeroSense_Recording_Firmware/`](AeroSense_Recording_Firmware/AeroSense_Recording_Firmware.ino) | The version (15 November 2025) that recorded rows 1–7,864 of `data/Sensor_Dataset.csv`. Dust: one ADC reading per loop, LED of the dust sensor not pulsed, 200 µg/m³ per volt above a baseline that follows the signal (α = 0.001 per reading). Prints the 13 values and its own label. |
| [`AeroSense_Firmware/`](AeroSense_Firmware/AeroSense_Firmware.ino) | Later version, not used for the recorded data: pulses the dust-sensor LED from GPIO4, 2000 µg/m³ per volt above a baseline fixed after about 100 readings, Wi-Fi web page. |
| [`sensor_calibration/`](sensor_calibration/sensor_calibration.ino) | Test sketch with the conversions of the later version (pulsed LED, 2000 µg/m³ per volt). Its MQ-135 "calibration" estimates R0 by assuming clean air at start-up; it is not a calibration against a reference. |

In all versions, PM2.5 and PM10 are fixed multiples (0.65 and 1.35) of the dust value, and the seven gas values are
generic power-law functions of one MQ-135 resistance ratio. None of them is a calibrated concentration. Wi-Fi
credentials are placeholders.

Pins (ESP32-S3): DHT22 data GPIO8, MQ-135 analog GPIO6, dust-sensor analog GPIO5 (LED drive GPIO4 in the later
version).
