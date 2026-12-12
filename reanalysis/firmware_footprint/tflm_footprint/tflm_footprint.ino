// Compile-time footprint of the int8 MLP (aerosense_reanalysis.py -> results/model_data.h) on the ESP32-S3.
// Build twice (footprint.py): -DWITH_MODEL=1 (model + TFLM interpreter) and -DWITH_MODEL=0 (same sketch
// without them). The differences of "Sketch uses" (flash) and "Global variables use" (static RAM, incl. the
// tensor arena) are the reported footprint. Latency, the arena actually used and the agreement with the host
// were measured on an ESP32-S3 board with device_benchmark/ (results/device_benchmark.json).
#include <Arduino.h>

#ifndef WITH_MODEL
#define WITH_MODEL 1
#endif

volatile int8_t g_in[24];  // placeholder input (prevents the compiler from removing the inference)

#if WITH_MODEL
#include "model_data.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
constexpr int kArenaBytes = 8192;
alignas(16) static uint8_t g_arena[kArenaBytes];
static tflite::MicroMutableOpResolver<4> g_resolver;
#endif

void setup() {
  Serial.begin(115200);
#if WITH_MODEL
  const tflite::Model *model = tflite::GetModel(g_model);
  g_resolver.AddFullyConnected();
  g_resolver.AddSoftmax();
  g_resolver.AddQuantize();
  g_resolver.AddDequantize();
  static tflite::MicroInterpreter interp(model, g_resolver, g_arena, kArenaBytes);
  if (interp.AllocateTensors() != kTfLiteOk) {
    Serial.println("AllocateTensors failed");
    return;
  }
  TfLiteTensor *in = interp.input(0);
  for (int i = 0; i < 24; i++) in->data.int8[i] = g_in[i];
  uint32_t t0 = micros();
  interp.Invoke();
  uint32_t dt = micros() - t0;
  TfLiteTensor *out = interp.output(0);
  int best = 0;
  for (int k = 1; k < 6; k++)
    if (out->data.int8[k] > out->data.int8[best]) best = k;
  Serial.printf("class=%d invoke_us=%lu arena_used=%u\n", best, (unsigned long)dt,
                (unsigned)interp.arena_used_bytes());
#else
  int s = 0;
  for (int i = 0; i < 24; i++) s += g_in[i];
  Serial.printf("no model %d\n", s);
#endif
}

void loop() { delay(1000); }
