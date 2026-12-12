"""Checks that link the dataset, the original serial log and the recording firmware.

1. The original serial log (data/raw_dataset.csv, 14 fields per line, no header) contains 7,865 readings; its readings
   2-7,865 are identical, in all 13 values and the label, to the first 7,864 rows of data/Sensor_Dataset.csv.
2. The label function of firmware_recording/AeroSense_recording_firmware.ino, re-implemented below, reproduces the
   logged labels, which identifies this version as the recording firmware.
3. Behavior of the dust channel: peaks of the episodes at or above USG and the zero readings that follow them.

Usage: python verify_recording_firmware.py --data data
"""
import argparse
import math
import os

import numpy as np
import pandas as pd

COLS = ["Humidity", "Temperature", "CO2_ppm", "NH3_ppm", "NOX_ppm", "Alcohol_ppm", "Benzene_ppm", "Toluene_ppm",
        "Smoke_ppm", "MQ135_ppm_raw", "Dust", "PM2.5", "PM10", "Air_Quality_Level"]
NAMES = ["Good", "Moderate", "Unhealthy for Sensitive Groups", "Unhealthy", "Very Unhealthy", "Hazardous", "Severe"]


def band(v, ubs):
    if not math.isfinite(v) or v <= 0:
        return -1
    for i, ub in enumerate(ubs):
        if v <= ub:
            return i
    return len(ubs)


def firmware_labels(raw):
    """classifyAirQuality() of the recording firmware: max(PM score, gas score + spike boost)."""
    prev_co2 = prev_smoke = float("nan")
    out = []
    for r in raw.itertuples(index=False):
        pm25, pm10 = r[11], r[12]
        pmv = pm25 if (math.isfinite(pm25) and pm25 > 0) else pm10
        ps = band(pmv, [12.0, 35.4, 55.4, 150.4, 250.4, 350.4])
        co2, smoke = r[2], r[8]
        gs = max(band(co2, [800, 1200, 2000, 5000]), band(smoke, [50, 100, 300, 600]),
                 band(max(r[3], r[4], r[5], r[6], r[7]), [10, 50, 100, 300]))
        boost = 0
        if math.isfinite(prev_co2) and co2 > 400 and abs(co2 - prev_co2) / max(abs(prev_co2), 1.0) > 0.3:
            boost += 1
        if math.isfinite(prev_smoke) and smoke > 20 and abs(smoke - prev_smoke) / max(abs(prev_smoke), 1.0) > 0.3:
            boost += 1
        prev_co2, prev_smoke = co2, smoke
        if gs >= 0:
            gs = min(gs + boost, 6)
        s = max(ps, gs)
        out.append("Unknown" if s < 0 else NAMES[s])
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    raw = pd.read_csv(os.path.join(a.data, "raw_dataset.csv"), header=None, names=COLS)
    ds = pd.read_csv(os.path.join(a.data, "Sensor_Dataset.csv"), encoding="utf-8-sig")
    n = 7864
    same = np.isclose(raw[COLS[:13]].iloc[1:n + 1].to_numpy(float), ds[COLS[:13]].iloc[:n].to_numpy(float),
                      atol=1e-9).all(axis=1)
    same &= raw["Air_Quality_Level"].iloc[1:n + 1].to_numpy() == ds["Air_Quality_Level"].iloc[:n].to_numpy()
    print(f"serial log: {len(raw)} readings; readings 2-{n + 1} identical to dataset rows 1-{n}: {same.sum()} of {n}")

    lab = firmware_labels(raw)
    agree = lab == raw["Air_Quality_Level"].to_numpy()
    print(f"firmware label function reproduces {agree.sum()} of {len(raw)} logged labels")

    rec = ds.iloc[:n]
    pm = np.floor(rec["PM2.5"].to_numpy(float) * 10 + 1e-9) / 10
    dust = rec["Dust"].to_numpy(float)
    ge = (pm >= 35.5).astype(int)
    starts = np.flatnonzero(np.diff(np.r_[0, ge]) == 1)
    ends = np.flatnonzero(np.diff(np.r_[ge, 0]) == -1)
    print(f"dust channel: maximum {dust.max():.1f}, share of exact zeros {np.mean(dust == 0):.3f}")
    for s, e in zip(starts, ends):
        print(f"  episode at reading {s + 1:5d}: {e - s + 1:4d} readings, peak {dust[s:e + 1].max():6.1f}, "
              f"zeros among the next 300 readings: {(dust[e + 1:e + 301] == 0).sum():3d}")


if __name__ == "__main__":
    main()
