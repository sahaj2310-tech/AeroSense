"""Compile, flash and run tflm_benchmark on an ESP32-S3 and write results/device_benchmark.json.
Usage: python run_benchmark.py --port COM5 [--fqbn esp32:esp32:esp32s3] [--compile-only]
Needs arduino-cli with the Arduino-ESP32 core 3.x and pyserial. Run make_vectors.py first.
If the board is connected through the ESP32-S3's native USB port (USB VID 303A), the sketch is built with
USB CDC on boot so that its serial output appears on that port."""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SKETCH = os.path.join(HERE, "tflm_benchmark")
RES = os.path.join(os.path.dirname(HERE), "results")


def run(cmd):
    out = subprocess.run(cmd, capture_output=True, text=True)
    txt = out.stdout + out.stderr
    if out.returncode != 0:
        raise SystemExit(" ".join(cmd) + "\n" + txt[-3000:])
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--fqbn", default="esp32:esp32:esp32s3")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--timeout", type=float, default=120)
    a = ap.parse_args()
    import serial
    from serial.tools import list_ports

    fqbn, port_info = a.fqbn, None
    if a.port:
        port_info = next((p for p in list_ports.comports() if p.device == a.port), None)
        if port_info is not None and port_info.vid == 0x303A and "CDCOnBoot" not in fqbn:
            fqbn += (":" if fqbn.count(":") == 2 else ",") + "CDCOnBoot=cdc"
    shutil.copy(os.path.join(RES, "model_data.h"), os.path.join(SKETCH, "model_data.h"))
    build = os.path.join(HERE, "_build")
    txt = run(["arduino-cli", "compile", "--fqbn", fqbn, "--build-path", build, SKETCH])
    sizes = [ln.strip() for ln in txt.splitlines() if "Sketch uses" in ln or "Global variables" in ln]
    print("\n".join(sizes))
    if a.compile_only or not a.port:
        return
    run(["arduino-cli", "upload", "--fqbn", fqbn, "--port", a.port, "--input-dir", build, SKETCH])
    time.sleep(1.5)
    line, log = None, []
    with serial.Serial(a.port, 115200, timeout=1) as s:
        t0 = time.time()
        while time.time() - t0 < a.timeout:
            raw = s.readline().decode("utf-8", "replace").strip()
            if raw:
                log.append(raw)
                print(raw[:200])
            if raw.startswith("BENCH_JSON "):
                line = raw[len("BENCH_JSON "):]
                break
    if line is None:
        raise SystemExit("no BENCH_JSON line received; serial output:\n" + "\n".join(log[-40:]))
    dev = json.loads(line)
    cores = run(["arduino-cli", "core", "list"])
    res = {"date": datetime.date.today().isoformat(), "fqbn": fqbn, "port": a.port,
           "usb": None if port_info is None else f"{port_info.vid:04X}:{port_info.pid:04X} {port_info.description}",
           "cores": [ln for ln in cores.splitlines() if "esp32" in ln], "compile": sizes, "device": dev}
    vi = os.path.join(HERE, "vectors_info.json")
    if os.path.exists(vi):
        res["vectors"] = json.load(open(vi, encoding="utf-8"))
    with open(os.path.join(RES, "device_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
