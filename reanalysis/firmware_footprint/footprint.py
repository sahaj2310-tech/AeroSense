"""Compile tflm_footprint.ino with and without the int8 model and write results/footprint.json.
Usage: python footprint.py [--fqbn esp32:esp32:esp32s3]  (needs arduino-cli with the Arduino-ESP32 core 3.x)"""
import argparse
import json
import os
import re
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
SKETCH = os.path.join(HERE, 'tflm_footprint')
RES = os.path.join(os.path.dirname(HERE), 'results')


def build(fqbn, with_model, build_dir):
    cmd = ['arduino-cli', 'compile', '--fqbn', fqbn, '--build-path', build_dir,
           '--build-property', f'compiler.cpp.extra_flags=-DWITH_MODEL={1 if with_model else 0}', SKETCH]
    out = subprocess.run(cmd, capture_output=True, text=True)
    txt = out.stdout + out.stderr
    if out.returncode != 0:
        raise SystemExit(txt[-3000:])
    flash = int(re.search(r'Sketch uses (\d+) bytes', txt).group(1))
    ram = int(re.search(r'Global variables use (\d+) bytes', txt).group(1))
    return flash, ram, [ln for ln in txt.splitlines() if 'Sketch uses' in ln or 'Global variables' in ln]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fqbn', default='esp32:esp32:esp32s3')
    a = ap.parse_args()
    shutil.copy(os.path.join(RES, 'model_data.h'), os.path.join(SKETCH, 'model_data.h'))
    f1, r1, l1 = build(a.fqbn, True, os.path.join(HERE, '_build_model'))
    f0, r0, l0 = build(a.fqbn, False, os.path.join(HERE, '_build_base'))
    ver = subprocess.run(['arduino-cli', 'core', 'list'], capture_output=True, text=True).stdout
    res = {'fqbn': a.fqbn, 'with_model': {'flash_bytes': f1, 'static_ram_bytes': r1, 'lines': l1},
           'without_model': {'flash_bytes': f0, 'static_ram_bytes': r0, 'lines': l0},
           'flash_increase_kB': (f1 - f0) / 1024, 'ram_increase_kB': (r1 - r0) / 1024, 'arena_bytes': 8192,
           'model_bytes': os.path.getsize(os.path.join(RES, 'mlp_int8.tflite')),
           'cores': [ln for ln in ver.splitlines() if 'esp32' in ln],
           'note': 'compile-time sizes; latency and arena use measured on a board: results/device_benchmark.json'}
    with open(os.path.join(RES, 'footprint.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
