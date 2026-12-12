// On-device benchmark of the int8 MLP (results/mlp_int8.tflite, F_full, h = 60 s) on the ESP32-S3.
// Same model, op resolver and 8,192-byte tensor arena as firmware_footprint/tflm_footprint.
// Test vectors (test_vectors.h) are real 60-s windows of the recorded series with the int8 outputs of the
// TensorFlow Lite interpreter on the host (make_vectors.py). The sketch measures
//   1. kernel agreement: host-quantized inputs -> Invoke(); outputs compared with the host interpreter
//      (default kernels, g_ref, and TensorFlow Lite reference kernels, g_bref)
//   2. full on-device path: raw window -> 24 features (float32) -> standardization -> int8 -> Invoke()
//   3. timing of every step with the CPU cycle counter over kRep passes through all kN vectors
//   4. tensor arena actually used, heap and stack use
// and prints one line "BENCH_JSON {...}" (repeated every 5 s). run_benchmark.py flashes it and saves the line.
#include <Arduino.h>
#include <esp_heap_caps.h>
#include "model_data.h"
#include "test_vectors.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"

constexpr int kArenaBytes = 8192;
constexpr int kRep = 10;     // timed passes through all vectors
constexpr int kWarm = 20;    // untimed warm-up inferences
alignas(16) static uint8_t g_arena[kArenaBytes];
static tflite::MicroMutableOpResolver<4> g_resolver;
static uint32_t g_cyc_inv[kRep * kN], g_cyc_feat[kRep * kN], g_cyc_e2e[kRep * kN];
static String g_json;

static int cmp_u32(const void *a, const void *b) {
  uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
  return (x > y) - (x < y);
}

// statistics of a cycle-count array in microseconds: min, median, mean, p99, max
static String stats_us(uint32_t *c, int n, float mhz) {
  double sum = 0;
  for (int i = 0; i < n; i++) sum += c[i];
  qsort(c, n, sizeof(uint32_t), cmp_u32);
  char b[200];
  snprintf(b, sizeof(b), "{\"min\":%.2f,\"median\":%.2f,\"mean\":%.2f,\"p99\":%.2f,\"max\":%.2f,\"n\":%d}",
           c[0] / mhz, c[n / 2] / mhz, sum / n / mhz, c[(int)(0.99 * (n - 1))] / mhz, c[n - 1] / mhz, n);
  return String(b);
}

// window -> 24 features in the order of aerosense_reanalysis.window_features (per channel: last, mean,
// min, max, population SD, least-squares slope), standardized and quantized to the model input
static void features_q(const float win[kCh][kW], float sc, int zp, int8_t *q) {
  const float xm = (kW - 1) / 2.0f;
  float sxx = 0;
  for (int i = 0; i < kW; i++) sxx += (i - xm) * (i - xm);
  for (int c = 0; c < kCh; c++) {
    const float *v = win[c];
    float s = 0, mn = v[0], mx = v[0];
    for (int i = 0; i < kW; i++) {
      s += v[i];
      if (v[i] < mn) mn = v[i];
      if (v[i] > mx) mx = v[i];
    }
    float mean = s / kW, ss = 0, sxy = 0;
    for (int i = 0; i < kW; i++) {
      float d = v[i] - mean;
      ss += d * d;
      sxy += d * (i - xm);
    }
    float f[6] = {v[kW - 1], mean, mn, mx, sqrtf(ss / kW), sxy / sxx};
    for (int k = 0; k < 6; k++) {
      int j = c * 6 + k;
      float z = (f[k] - g_mean[j]) / g_sd[j];
      long r = lroundf(z / sc) + zp;
      q[j] = (int8_t)(r < -128 ? -128 : (r > 127 ? 127 : r));
    }
  }
}

static int argmax6(const int8_t *o) {
  int b = 0;
  for (int k = 1; k < kC; k++)
    if (o[k] > o[b]) b = k;
  return b;
}

void setup() {
  Serial.begin(115200);
  delay(3000);  // time for the host to open the port
  const float mhz = getCpuFrequencyMhz();
  const uint32_t heap_before = ESP.getFreeHeap();
  const UBaseType_t stack_hwm_before = uxTaskGetStackHighWaterMark(NULL);

  const tflite::Model *model = tflite::GetModel(g_model);
  g_resolver.AddFullyConnected();
  g_resolver.AddSoftmax();
  g_resolver.AddQuantize();
  g_resolver.AddDequantize();
  static tflite::MicroInterpreter interp(model, g_resolver, g_arena, kArenaBytes);
  uint32_t c0 = ESP.getCycleCount();
  if (interp.AllocateTensors() != kTfLiteOk) {
    g_json = "{\"error\":\"AllocateTensors failed\"}";
    return;
  }
  const float alloc_us = (ESP.getCycleCount() - c0) / mhz;
  TfLiteTensor *in = interp.input(0), *out = interp.output(0);
  const float sc = in->params.scale;
  const int zp = in->params.zero_point;

  // 1. kernel agreement on host-quantized inputs
  int exact = 0, cls_ok = 0, max_abs = 0, acc_target = 0, exact_b = 0, cls_ok_b = 0, max_abs_b = 0;
  for (int n = 0; n < kN; n++) {
    memcpy(in->data.int8, g_q[n], kF);
    interp.Invoke();
    bool same = true, same_b = true;
    for (int k = 0; k < kC; k++) {
      int d = abs(out->data.int8[k] - g_ref[n][k]), db = abs(out->data.int8[k] - g_bref[n][k]);
      if (d) same = false;
      if (db) same_b = false;
      if (d > max_abs) max_abs = d;
      if (db > max_abs_b) max_abs_b = db;
    }
    exact += same;
    exact_b += same_b;
    int p = argmax6(out->data.int8);
    cls_ok += (p == g_ref_cls[n]);
    cls_ok_b += (p == g_bref_cls[n]);
    acc_target += (p == g_target[n]);
  }
  // 2. full on-device path from the raw window
  int q_same = 0, q_maxdiff = 0, cls_e2e = 0;
  int8_t q[kF];
  for (int n = 0; n < kN; n++) {
    features_q(g_win[n], sc, zp, q);
    bool same = true;
    for (int j = 0; j < kF; j++) {
      int d = abs(q[j] - g_q[n][j]);
      if (d) same = false;
      if (d > q_maxdiff) q_maxdiff = d;
    }
    q_same += same;
    memcpy(in->data.int8, q, kF);
    interp.Invoke();
    cls_e2e += (argmax6(out->data.int8) == g_ref_cls[n]);
  }
  // 3. timing
  for (int w = 0; w < kWarm; w++) {
    memcpy(in->data.int8, g_q[w % kN], kF);
    interp.Invoke();
  }
  volatile int sink = 0;
  for (int r = 0; r < kRep; r++)
    for (int n = 0; n < kN; n++) {
      int idx = r * kN + n;
      uint32_t t0 = ESP.getCycleCount();
      features_q(g_win[n], sc, zp, q);
      uint32_t t1 = ESP.getCycleCount();
      memcpy(in->data.int8, q, kF);
      uint32_t t2 = ESP.getCycleCount();
      interp.Invoke();
      int p = argmax6(out->data.int8);
      uint32_t t3 = ESP.getCycleCount();
      sink += p;
      g_cyc_feat[idx] = t1 - t0;
      g_cyc_inv[idx] = t3 - t2;
      g_cyc_e2e[idx] = t3 - t0;
    }
  (void)sink;
  // 4. memory
  const UBaseType_t stack_hwm_after = uxTaskGetStackHighWaterMark(NULL);
  char b[1100];
  snprintf(b, sizeof(b),
           "{\"chip\":\"%s rev %d\",\"cpu_mhz\":%d,\"flash_chip_bytes\":%lu,\"psram_bytes\":%lu,"
           "\"sdk\":\"%s\",\"arduino_core\":\"%d.%d.%d\",\"n_vectors\":%d,\"timed_passes\":%d,"
           "\"arena_bytes\":%d,\"arena_used_bytes\":%u,\"allocate_tensors_us\":%.1f,"
           "\"input_scale\":%.9g,\"input_zero_point\":%d,"
           "\"kernel_outputs_identical\":%d,\"kernel_max_abs_output_diff\":%d,\"kernel_class_agree\":%d,"
           "\"refkernel_outputs_identical\":%d,\"refkernel_max_abs_output_diff\":%d,\"refkernel_class_agree\":%d,"
           "\"device_inputs_identical\":%d,\"device_inputs_max_abs_diff\":%d,\"device_path_class_agree\":%d,"
           "\"class_equals_target\":%d,"
           "\"heap_total\":%lu,\"heap_free_before_model\":%lu,\"heap_free_after\":%lu,\"heap_min_free\":%lu,"
           "\"heap_largest_block\":%lu,\"internal_free\":%u,\"loop_stack_bytes\":%u,"
           "\"stack_hwm_before\":%u,\"stack_hwm_after\":%u,",
           ESP.getChipModel(), ESP.getChipRevision(), (int)mhz, (unsigned long)ESP.getFlashChipSize(),
           (unsigned long)ESP.getPsramSize(), ESP.getSdkVersion(), ESP_ARDUINO_VERSION_MAJOR,
           ESP_ARDUINO_VERSION_MINOR, ESP_ARDUINO_VERSION_PATCH, kN, kRep, kArenaBytes,
           (unsigned)interp.arena_used_bytes(), alloc_us, sc, zp, exact, max_abs, cls_ok, exact_b, max_abs_b,
           cls_ok_b, q_same, q_maxdiff,
           cls_e2e, acc_target, (unsigned long)ESP.getHeapSize(), (unsigned long)heap_before,
           (unsigned long)ESP.getFreeHeap(), (unsigned long)ESP.getMinFreeHeap(),
           (unsigned long)ESP.getMaxAllocHeap(), (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
           (unsigned)getArduinoLoopTaskStackSize(), (unsigned)stack_hwm_before, (unsigned)stack_hwm_after);
  g_json = String(b) + "\"invoke_us\":" + stats_us(g_cyc_inv, kRep * kN, mhz) +
           ",\"features_quantize_us\":" + stats_us(g_cyc_feat, kRep * kN, mhz) +
           ",\"window_to_class_us\":" + stats_us(g_cyc_e2e, kRep * kN, mhz) + "}";
}

void loop() {
  Serial.print("BENCH_JSON ");
  Serial.println(g_json);
  delay(5000);
}
