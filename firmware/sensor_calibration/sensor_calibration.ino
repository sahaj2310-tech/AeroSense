#include <Arduino.h>
#include "DHT.h"
#include <math.h>

// ================= DHT22 SETUP =================
#define DHTPIN 8
#define DHTTYPE DHT22
DHT dht(DHTPIN, DHTTYPE);

// ================= MQ135 SETUP =================
const int MQ135_PIN  = 6;      // A0 of MQ135 -> GPIO 6 (ADC)
const float MQ135_RL = 10000.0;
const float MQ135_VCC = 5.0;
const float ADC_VREF = 3.3;
const int   ADC_MAX  = 4095;

float mq135_r0 = 10000.0;
const float MQ135_CLEAN_AIR_RATIO = 3.6;

struct GasCurve {
  const char *name;
  float A;
  float B;
};

GasCurve gasCurves[] = {
  { "CO2",      110.47, -2.862 },
  { "NH3",      102.2,  -2.473 },
  { "NOx",      90.0,   -2.5   },
  { "Alcohol",  170.0,  -2.8   },
  { "Benzene",  150.0,  -3.0   },
  { "Toluene",  130.0,  -2.95  },
  { "Smoke",    100.0,  -2.6   }
};
const int NUM_GASES = sizeof(gasCurves) / sizeof(gasCurves[0]);

float mq135_adcToVoltage(int adcRaw) {
  return (adcRaw * ADC_VREF) / ADC_MAX;
}

float mq135_getRs(int adcRaw) {
  float vOut = mq135_adcToVoltage(adcRaw);
  if (vOut <= 0.0f) return 1e9;
  return MQ135_RL * (MQ135_VCC - vOut) / vOut;
}

float mq135_getPpm(float rs_r0, const GasCurve &curve) {
  if (rs_r0 <= 0.0f) return 0;
  return curve.A * powf(rs_r0, curve.B);
}

void calibrateMQ135() {
  const int CAL_SAMPLES = 200;
  double rsSum = 0;

  Serial.println("Calibrating MQ135...");
  for (int i = 0; i < CAL_SAMPLES; i++) {
    int adcRaw = analogRead(MQ135_PIN);
    float rs   = mq135_getRs(adcRaw);
    rsSum += rs;
    delay(50);
  }
  float rsAir = rsSum / CAL_SAMPLES;
  mq135_r0    = rsAir / MQ135_CLEAN_AIR_RATIO;

  Serial.print("MQ135 R0 = ");
  Serial.println(mq135_r0);
}

// ================= GP2Y1014 DUST SENSOR =================
// LED- pin from the dust sensor -> GPIO 4
// Vo (analog output) from the dust sensor -> GPIO 5 (ADC)
const int dustLED = 4;
const int dustPin = 5;

// Baseline + smoothing
float dustBaselineVoltage = 0.0f;
int   dustBaselineCount   = 0;
bool  dustBaselineLocked  = false;

float smoothedDust = 0.0f;

// Smoothing & scaling
const float DUST_SMOOTH_ALPHA = 0.2f;      // like old MEASURE_ALPHA
const float DUST_UG_PER_VOLT  = 2000.0f;   // tuned from your test (~25–40 µg/m³ indoors)

float readDustVoltage() {
  int adcValue;

  // GP2Y1014 sampling timing
  digitalWrite(dustLED, LOW);     // LED ON (active LOW)
  delayMicroseconds(280);

  adcValue = analogRead(dustPin);

  delayMicroseconds(40);
  digitalWrite(dustLED, HIGH);    // LED OFF
  delayMicroseconds(9680);

  // Convert ADC to voltage (3.3 V reference, 12-bit ADC)
  return (float)adcValue * (3.3f / 4095.0f);
}

// ================= SETUP =================
void setup() {
  Serial.begin(115200);
  delay(1000);

  dht.begin();
  analogReadResolution(12);
  // --- Dust sensor LED pin setup ---
  pinMode(dustLED, OUTPUT);
  digitalWrite(dustLED, HIGH);  // LED OFF initially
  calibrateMQ135();

  Serial.println();
  Serial.println("Initialization complete. Streaming CSV on Serial.");

  // Print CSV header (unchanged)
  Serial.println("humidity,temperature,co2_ppm,nh3_ppm,nox_ppm,alcohol_ppm,benzene_ppm,toluene_ppm,smoke_ppm,mq135_ppm_raw,dust,pm25,pm10");
}

// ================= LOOP =================
void loop() {
  // ---- DHT22 ----
  float humidity    = dht.readHumidity();
  float temperature = dht.readTemperature();
  if (isnan(humidity) || isnan(temperature)) { humidity = 0; temperature = 0; }

  // ---- MQ135 ----
  int adcRaw = analogRead(MQ135_PIN);
  float rs    = mq135_getRs(adcRaw);
  float rs_r0 = rs / mq135_r0;

  float gasPpm[NUM_GASES];
  for (int i = 0; i < NUM_GASES; i++) {
    gasPpm[i] = mq135_getPpm(rs_r0, gasCurves[i]);
    if (!isfinite(gasPpm[i]) || gasPpm[i] < 0) gasPpm[i] = 0;
  }

  float mq135_ppm_raw = gasPpm[0];

  // ---- GP2Y1014 ----
  float dustVoltage = readDustVoltage();

  // Build a baseline from the first ~100 samples
  if (!dustBaselineLocked) {
    dustBaselineVoltage =
      ((dustBaselineVoltage * dustBaselineCount) + dustVoltage) / (dustBaselineCount + 1);
    dustBaselineCount++;

    if (dustBaselineCount >= 100) {
      dustBaselineLocked = true;  // lock baseline after startup
    }
  }

  float deltaV = dustVoltage - dustBaselineVoltage;
  if (deltaV < 0.0f) deltaV = 0.0f;

  // Convert delta voltage to dust concentration (µg/m³)
  float dustInstant = deltaV * DUST_UG_PER_VOLT;

  // Exponential smoothing like before
  smoothedDust =
    (1.0f - DUST_SMOOTH_ALPHA) * smoothedDust +
    DUST_SMOOTH_ALPHA * dustInstant;

  // Derive PM2.5 and PM10 from dust (simple proportional model)
  float pm25 = smoothedDust * 0.65f;
  float pm10 = smoothedDust * 1.35f;

  // ---- CSV OUTPUT (UNCHANGED) ----
  Serial.print(humidity, 2);        Serial.print(",");
  Serial.print(temperature, 2);     Serial.print(",");
  Serial.print(gasPpm[0], 2);       Serial.print(",");
  Serial.print(gasPpm[1], 2);       Serial.print(",");
  Serial.print(gasPpm[2], 2);       Serial.print(",");
  Serial.print(gasPpm[3], 2);       Serial.print(",");
  Serial.print(gasPpm[4], 2);       Serial.print(",");
  Serial.print(gasPpm[5], 2);       Serial.print(",");
  Serial.print(gasPpm[6], 2);       Serial.print(",");
  Serial.print(mq135_ppm_raw, 2);   Serial.print(",");
  Serial.print(smoothedDust, 1);    Serial.print(",");
  Serial.print(pm25, 1);            Serial.print(",");
  Serial.println(pm10, 1);

  delay(1000);
}
