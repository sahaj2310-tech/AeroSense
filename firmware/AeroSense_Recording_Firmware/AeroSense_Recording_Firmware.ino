// AeroSense recording firmware (version of 15 November 2025). This version recorded rows 1-7,864 of
// data/Sensor_Dataset.csv. Unchanged except for this header comment and the Wi-Fi credentials (placeholders).
// Dust conversion: 200 ug/m3 per volt above a baseline that follows the signal (alpha = 0.001 per reading);
// the infrared LED of the dust sensor is not pulsed. PM2.5 = 0.65 x dust, PM10 = 1.35 x dust.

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
const int dustPin = 5;

float baselineVoltage = 0;
bool baselineInit = false;
const float BASELINE_ALPHA = 0.001;
const float MEASURE_ALPHA  = 0.2;
float smoothedDust = 0;

// ================== WIFI + WEB SERVER (NEW) ==================
#include <WiFi.h>
#include <WebServer.h>

const char* WIFI_SSID     = "YOUR_SSID";      // redacted
const char* WIFI_PASSWORD = "YOUR_PASSWORD";  // redacted

WebServer server(80);

// Latest values for web dashboard (updated every loop)
float g_humidity    = 0;
float g_temperature = 0;
float g_co2         = 0;
float g_nh3         = 0;
float g_nox         = 0;
float g_alcohol     = 0;
float g_benzene     = 0;
float g_toluene     = 0;
float g_smoke       = 0;
float g_mq135_raw   = 0;
float g_dust        = 0;
float g_pm25        = 0;
float g_pm10        = 0;

// ==== NEW: Air quality label global ====
String g_airQuality = "Unknown";

// Unique HTML dashboard (stored in flash)
const char MAIN_page[] PROGMEM = R"=====(<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>ESP Air Quality Lab</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <style>
    :root {
      --bg: #050816;
      --card-bg: rgba(15,23,42,0.88);
      --accent: #22d3ee;
      --accent-soft: rgba(56,189,248,0.25);
      --text-main: #e5e7eb;
      --text-soft: #9ca3af;
      --danger: #f97373;
      --warning: #facc15;
      --ok: #4ade80;
    }
    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif;
    }
    body {
      min-height: 100vh;
      background:
        radial-gradient(circle at top left, #1d4ed8 0, transparent 50%),
        radial-gradient(circle at bottom right, #22d3ee 0, transparent 55%),
        var(--bg);
      color: var(--text-main);
      display: flex;
      align-items: stretch;
      justify-content: center;
      padding: 16px;
    }
    .shell {
      width: 100%;
      max-width: 1100px;
      background: radial-gradient(circle at top, rgba(148,163,184,0.12), transparent 55%);
      border-radius: 24px;
      border: 1px solid rgba(148,163,184,0.25);
      box-shadow:
        0 40px 80px rgba(15,23,42,0.9),
        0 0 0 1px rgba(15,23,42,0.9);
      padding: 20px;
      backdrop-filter: blur(18px);
      position: relative;
      overflow: hidden;
    }
    .shell::before {
      content: "";
      position: absolute;
      inset: -40%;
      background:
        conic-gradient(from 130deg,
          rgba(56,189,248,0.16),
          transparent,
          rgba(129,140,248,0.16),
          transparent,
          rgba(45,212,191,0.16),
          transparent);
      opacity: 0.4;
      mix-blend-mode: screen;
      pointer-events: none;
    }
    .shell-inner {
      position: relative;
      z-index: 1;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      gap: 12px;
      align-items: center;
      margin-bottom: 16px;
    }
    .title-block {
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .title {
      font-size: 1.4rem;
      font-weight: 650;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      display: inline-flex;
      align-items: center;
      gap: 8px;
    }
    .title span.badge {
      font-size: 0.6rem;
      padding: 2px 8px;
      border-radius: 999px;
      border: 1px solid var(--accent);
      color: var(--accent);
      text-transform: uppercase;
    }
    .subtitle {
      font-size: 0.8rem;
      color: var(--text-soft);
    }
    .status-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 6px 10px;
      border-radius: 999px;
      background: radial-gradient(circle at top left, rgba(56,189,248,0.3), transparent 60%);
      border: 1px solid rgba(148,163,184,0.5);
      font-size: 0.75rem;
    }
    .status-dot {
      width: 8px;
      height: 8px;
      border-radius: 999px;
      background: #22c55e;
      box-shadow: 0 0 12px rgba(34,197,94,0.9);
    }
    .status-pill span {
      color: var(--text-soft);
    }
    main {
      display: grid;
      grid-template-columns: minmax(0, 2fr) minmax(0, 2.3fr);
      gap: 16px;
    }
    @media (max-width: 800px) {
      main {
        grid-template-columns: minmax(0, 1fr);
      }
    }
    .card {
      background: radial-gradient(circle at top left, rgba(15,23,42,0.2), transparent 60%),
                  var(--card-bg);
      border-radius: 18px;
      padding: 14px 16px;
      border: 1px solid rgba(148,163,184,0.35);
      box-shadow: 0 18px 40px rgba(15,23,42,0.9);
    }
    .card-header {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      margin-bottom: 8px;
    }
    .card-title {
      font-size: 0.9rem;
      font-weight: 600;
      letter-spacing: 0.03em;
      text-transform: uppercase;
      color: #cbd5f5;
    }
    .card-caption {
      font-size: 0.7rem;
      color: var(--text-soft);
    }

    .grid-2 {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }
    .metric {
      padding: 10px 10px 9px;
      border-radius: 14px;
      border: 1px solid rgba(148,163,184,0.25);
      background: radial-gradient(circle at top, rgba(30,64,175,0.35), transparent 65%);
      display: flex;
      flex-direction: column;
      gap: 3px;
    }
    .metric-label {
      font-size: 0.72rem;
      color: var(--text-soft);
    }
    .metric-value {
      font-size: 1.15rem;
      font-weight: 650;
      display: flex;
      align-items: baseline;
      gap: 4px;
    }
    .metric-unit {
      font-size: 0.7rem;
      color: var(--text-soft);
    }

    .chip-row {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 6px;
    }
    .chip {
      font-size: 0.68rem;
      padding: 3px 8px;
      border-radius: 999px;
      border: 1px solid rgba(148,163,184,0.4);
      background: radial-gradient(circle at bottom, rgba(15,23,42,0.7), transparent 60%);
      color: var(--text-soft);
    }

    .bar-row {
      display: flex;
      flex-direction: column;
      gap: 6px;
      margin-top: 8px;
    }
    .bar-group {
      display: flex;
      flex-direction: column;
      gap: 3px;
    }
    .bar-label-row {
      display: flex;
      justify-content: space-between;
      font-size: 0.7rem;
      color: var(--text-soft);
    }
    .bar-outer {
      width: 100%;
      height: 7px;
      border-radius: 999px;
      background: rgba(15,23,42,0.9);
      overflow: hidden;
      position: relative;
      border: 1px solid rgba(30,64,175,0.7);
    }
    .bar-inner {
      position: absolute;
      inset: 0;
      width: 0%;
      border-radius: inherit;
      background-image: linear-gradient(90deg, var(--accent), #6366f1);
      box-shadow: 0 0 16px rgba(56,189,248,0.9);
      transition: width 0.35s ease-out;
    }

    .gases-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 8px;
      margin-top: 4px;
    }
    @media (max-width: 800px) {
      .gases-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }
    }
    .gas-pill {
      padding: 7px 9px;
      border-radius: 12px;
      border: 1px solid rgba(148,163,184,0.35);
      background: radial-gradient(circle at top right, rgba(34,197,235,0.25), transparent 60%);
      display: flex;
      flex-direction: column;
      gap: 2px;
    }
    .gas-name {
      font-size: 0.7rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: #e5e7eb;
    }
    .gas-value {
      font-size: 0.78rem;
      color: var(--text-soft);
    }
    .gas-value span {
      font-size: 0.9rem;
      font-weight: 600;
      color: var(--accent);
    }

    footer {
      margin-top: 10px;
      font-size: 0.65rem;
      color: var(--text-soft);
      display: flex;
      justify-content: space-between;
      gap: 8px;
      flex-wrap: wrap;
    }
    .tag {
      padding: 2px 7px;
      border-radius: 999px;
      border: 1px solid rgba(148,163,184,0.4);
    }
    .mono {
      font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
    }
  </style>
</head>
<body>
  <div class="shell">
    <div class="shell-inner">
      <header>
        <div class="title-block">
          <div class="title">
            ESP AIR QUALITY LAB
            <span class="badge">LIVE STREAM</span>
          </div>
          <div class="subtitle">
            Real-time snapshot of temperature, humidity, volatile gases and particulate matter.
          </div>
        </div>
        <div class="status-pill">
          <div class="status-dot"></div>
          <span id="statusText">Streaming…</span>
        </div>
      </header>

      <main>
        <!-- LEFT COLUMN -->
        <section class="card">
          <div class="card-header">
            <div class="card-title">Environment</div>
            <div class="card-caption">Comfort band overview</div>
          </div>

          <div class="grid-2">
            <div class="metric">
              <div class="metric-label">Temperature</div>
              <div class="metric-value">
                <span id="tempValue">--</span>
                <span class="metric-unit">°C</span>
              </div>
              <div class="chip-row">
                <span class="chip" id="tempChip">–</span>
              </div>
            </div>
            <div class="metric">
              <div class="metric-label">Humidity</div>
              <div class="metric-value">
                <span id="humValue">--</span>
                <span class="metric-unit">% RH</span>
              </div>
              <div class="chip-row">
                <span class="chip" id="humChip">–</span>
              </div>
            </div>
          </div>

          <div class="bar-row">
            <div class="bar-group">
              <div class="bar-label-row">
                <span>Dust Load</span>
                <span id="dustLabel" class="mono">-- μg/m³</span>
              </div>
              <div class="bar-outer">
                <div class="bar-inner" id="dustBar"></div>
              </div>
            </div>
            <div class="bar-group">
              <div class="bar-label-row">
                <span>PM2.5</span>
                <span id="pm25Label" class="mono">-- μg/m³</span>
              </div>
              <div class="bar-outer">
                <div class="bar-inner" id="pm25Bar"></div>
              </div>
            </div>
            <div class="bar-group">
              <div class="bar-label-row">
                <span>PM10</span>
                <span id="pm10Label" class="mono">-- μg/m³</span>
              </div>
              <div class="bar-outer">
                <div class="bar-inner" id="pm10Bar"></div>
              </div>
            </div>
          </div>
        </section>

        <!-- RIGHT COLUMN -->
        <section class="card">
          <div class="card-header">
            <div class="card-title">Volatile Gas Spectrum</div>
            <div class="card-caption">Multi-gas estimation from MQ135</div>
          </div>

          <div class="gases-grid">
            <div class="gas-pill">
              <div class="gas-name">CO₂</div>
              <div class="gas-value"><span id="co2Val">--</span> ppm</div>
            </div>
            <div class="gas-pill">
              <div class="gas-name">NH₃</div>
              <div class="gas-value"><span id="nh3Val">--</span> ppm</div>
            </div>
            <div class="gas-pill">
              <div class="gas-name">NOx</div>
              <div class="gas-value"><span id="noxVal">--</span> ppm</div>
            </div>
            <div class="gas-pill">
              <div class="gas-name">Alcohol</div>
              <div class="gas-value"><span id="alcVal">--</span> ppm</div>
            </div>
            <div class="gas-pill">
              <div class="gas-name">Benzene</div>
              <div class="gas-value"><span id="benzVal">--</span> ppm</div>
            </div>
            <div class="gas-pill">
              <div class="gas-name">Toluene</div>
              <div class="gas-value"><span id="tolVal">--</span> ppm</div>
            </div>
            <div class="gas-pill">
              <div class="gas-name">Smoke</div>
              <div class="gas-value"><span id="smokeVal">--</span> ppm</div>
            </div>
            <div class="gas-pill">
              <div class="gas-name">MQ135 (raw)</div>
              <div class="gas-value"><span id="rawVal">--</span> ppm</div>
            </div>
          </div>

          <div class="chip-row" style="margin-top:10px;">
            <span class="chip mono" id="summaryChip">Waiting for data…</span>
            <!-- NEW: Air Quality label chip -->
            <span class="chip mono" id="airQualityLabel" style="margin-left:8px;">Air Quality: --</span>
          </div>
        </section>
      </main>

      <footer>
        <div>Serial CSV stream is still active on USB.</div>
        <div class="tag mono" id="timeTag">Updated: --</div>
      </footer>
    </div>
  </div>

  <script>
    function classifyTemp(t) {
      if (isNaN(t)) return "No reading";
      if (t < 18) return "Cool · below comfort band";
      if (t <= 26) return "Comfortable temperature";
      return "Warm · above comfort band";
    }
    function classifyHum(h) {
      if (isNaN(h)) return "No reading";
      if (h < 30) return "Dry air";
      if (h <= 60) return "Comfort humidity";
      return "Humid conditions";
    }
    function setBar(id, value, max) {
      const el = document.getElementById(id);
      if (!el) return;
      const clamped = Math.max(0, Math.min(1, value / max));
      el.style.width = (clamped * 100).toFixed(1) + "%";
    }
    function formatNumber(x, digits) {
      if (isNaN(x)) return "--";
      return x.toFixed(digits);
    }

    async function pullData() {
      try {
        const res = await fetch("/data");
        if (!res.ok) throw new Error("Bad status");
        const d = await res.json();

        document.getElementById("statusText").textContent = "Live · " + d.sample_ms + " ms";

        document.getElementById("tempValue").textContent = formatNumber(d.temperature, 2);
        document.getElementById("humValue").textContent  = formatNumber(d.humidity, 2);
        document.getElementById("tempChip").textContent  = classifyTemp(d.temperature);
        document.getElementById("humChip").textContent   = classifyHum(d.humidity);

        document.getElementById("dustLabel").textContent = formatNumber(d.dust, 1) + " μg/m³";
        document.getElementById("pm25Label").textContent = formatNumber(d.pm25, 1) + " μg/m³";
        document.getElementById("pm10Label").textContent = formatNumber(d.pm10, 1) + " μg/m³";

        setBar("dustBar", d.dust, 300);
        setBar("pm25Bar", d.pm25, 150);
        setBar("pm10Bar", d.pm10, 200);

        document.getElementById("co2Val").textContent   = formatNumber(d.co2,   1);
        document.getElementById("nh3Val").textContent   = formatNumber(d.nh3,   1);
        document.getElementById("noxVal").textContent   = formatNumber(d.nox,   1);
        document.getElementById("alcVal").textContent   = formatNumber(d.alcohol, 1);
        document.getElementById("benzVal").textContent  = formatNumber(d.benzene, 1);
        document.getElementById("tolVal").textContent   = formatNumber(d.toluene, 1);
        document.getElementById("smokeVal").textContent = formatNumber(d.smoke, 1);
        document.getElementById("rawVal").textContent   = formatNumber(d.mq135_raw, 1);

        const summary = `CO₂ ${formatNumber(d.co2,1)} ppm · PM2.5 ${formatNumber(d.pm25,1)} μg/m³ · PM10 ${formatNumber(d.pm10,1)} μg/m³`;
        document.getElementById("summaryChip").textContent = summary;

        // NEW: update air quality chip
        if (d.air_quality !== undefined) {
          document.getElementById("airQualityLabel").textContent = "Air Quality: " + d.air_quality;
        }

        const now = new Date();
        document.getElementById("timeTag").textContent =
          "Updated: " + now.toLocaleTimeString();

      } catch (e) {
        document.getElementById("statusText").textContent = "Reconnecting…";
      }
    }

    setInterval(pullData, 1000);
    pullData();
  </script>
</body>
</html>)=====";

// HTTP handlers
void handleRoot() {
  server.send_P(200, "text/html", MAIN_page);
}

void handleData() {
  // send latest values as JSON
  String json = "{";
  json += "\"humidity\":"    + String(g_humidity, 2);
  json += ",\"temperature\":"+ String(g_temperature, 2);
  json += ",\"co2\":"        + String(g_co2, 2);
  json += ",\"nh3\":"        + String(g_nh3, 2);
  json += ",\"nox\":"        + String(g_nox, 2);
  json += ",\"alcohol\":"    + String(g_alcohol, 2);
  json += ",\"benzene\":"    + String(g_benzene, 2);
  json += ",\"toluene\":"    + String(g_toluene, 2);
  json += ",\"smoke\":"      + String(g_smoke, 2);
  json += ",\"mq135_raw\":"  + String(g_mq135_raw, 2);
  json += ",\"dust\":"       + String(g_dust, 1);
  json += ",\"pm25\":"       + String(g_pm25, 1);
  json += ",\"pm10\":"       + String(g_pm10, 1);
  // NEW: include air quality label in JSON
  json += ",\"air_quality\":\"" + g_airQuality + "\"";
  json += ",\"sample_ms\":1000";
  json += "}";
  server.send(200, "application/json", json);
}

// ================= SETUP =================
void setup() {
  Serial.begin(115200);
  delay(1000);

  dht.begin();
  analogReadResolution(12);

  calibrateMQ135();

  // ---- WiFi + Web server init (NEW) ----
  Serial.println();
  Serial.println("Connecting to WiFi...");
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println();
  Serial.print("WiFi connected. IP address: ");
  Serial.println(WiFi.localIP());   // <- open this in browser

  server.on("/", handleRoot);
  server.on("/data", handleData);
  server.begin();
  Serial.println("HTTP server started");

  // Print CSV header (unchanged)
  Serial.println("humidity,temperature,co2_ppm,nh3_ppm,nox_ppm,alcohol_ppm,benzene_ppm,toluene_ppm,smoke_ppm,mq135_ppm_raw,dust,pm25,pm10");
}

// ================= Helper: Air quality classification =================
// We'll use PM2.5 primarily (recommended). If PM2.5 is 0 or not present, we fallback to PM10.
// Categories: 7-level grouping (Good, Moderate, Unhealthy for Sensitive Groups, Unhealthy, Very Unhealthy, Hazardous, Severe)
// Thresholds for PM2.5 (μg/m3) using commonly used bins (approx):
// Good: 0 - 12
// Moderate: 12.1 - 35.4
// Unhealthy for Sensitive Groups: 35.5 - 55.4
// Unhealthy: 55.5 - 150.4
// Very Unhealthy: 150.5 - 250.4
// Hazardous: 250.5 - 350.4
// Severe/Hazardous+: >350.4
// ================= Helper: Air quality classification (MULTI-SENSOR) =================
// We use:
//  - PM2.5 / PM10   -> base AQI level
//  - CO2            -> stale/poor ventilation
//  - Smoke (MQ135)  -> combustion / burning
//  - Other gases    -> NOx, NH3, Alcohol, Benzene, Toluene
//  - Delta change   -> if CO2 / Smoke jump suddenly, we push category worse

String classifyAirQuality(float pm25, float pm10,
                          float co2, float nh3, float nox,
                          float alcohol, float benzene, float toluene,
                          float smoke) {
  // --- PM-based score ---
  auto pmScoreFromVal = [](float v) -> int {
    if (!isfinite(v) || v <= 0.0) return -1;  // unknown
    if (v <= 12.0)   return 0; // Good
    if (v <= 35.4)   return 1; // Moderate
    if (v <= 55.4)   return 2; // USG
    if (v <= 150.4)  return 3; // Unhealthy
    if (v <= 250.4)  return 4; // Very Unhealthy
    if (v <= 350.4)  return 5; // Hazardous
    return 6;                  // Severe
  };

  float pmVal = pm25;
  if (!isfinite(pmVal) || pmVal <= 0.0f) pmVal = pm10;
  int pmScore = pmScoreFromVal(pmVal);

  // --- Gas absolute scores ---
  // These thresholds are heuristic – relative, not real-world calibrated.
  auto co2ScoreFromVal = [](float v) -> int {
    if (!isfinite(v) || v <= 0.0) return -1;
    if (v <=  800)  return 0;
    if (v <= 1200)  return 1;
    if (v <= 2000)  return 2;
    if (v <= 5000)  return 3;
    return 4;
  };

  auto smokeScoreFromVal = [](float v) -> int {
    if (!isfinite(v) || v <= 0.0) return -1;
    if (v <=  50)  return 0;
    if (v <= 100)  return 1;
    if (v <= 300)  return 2;
    if (v <= 600)  return 3;
    return 4;
  };

  auto otherGasScoreFromVal = [](float v) -> int {
    if (!isfinite(v) || v <= 0.0) return -1;
    if (v <= 10)   return 0;
    if (v <= 50)   return 1;
    if (v <= 100)  return 2;
    if (v <= 300)  return 3;
    return 4;
  };

  float maxOtherGas = max(nh3, max(nox, max(alcohol, max(benzene, toluene))));

  int co2Score   = co2ScoreFromVal(co2);
  int smokeScore = smokeScoreFromVal(smoke);
  int otherScore = otherGasScoreFromVal(maxOtherGas);

  int gasScore = max(co2Score, max(smokeScore, otherScore));

  // --- Delta-change boost (spikes) ---
  // static = keep previous value across calls
  static float prevCO2   = NAN;
  static float prevSmoke = NAN;

  int deltaBoost = 0;

  if (isfinite(prevCO2) && isfinite(co2) && co2 > 400) {
    float denom = (fabs(prevCO2) < 1.0f) ? 1.0f : fabs(prevCO2);
    float relChange = fabs(co2 - prevCO2) / denom;
    if (relChange > 0.30f) {   // >30% jump
      deltaBoost++;
    }
  }

  if (isfinite(prevSmoke) && isfinite(smoke) && smoke > 20) {
    float denom = (fabs(prevSmoke) < 1.0f) ? 1.0f : fabs(prevSmoke);
    float relChange = fabs(smoke - prevSmoke) / denom;
    if (relChange > 0.30f) {   // >30% jump
      deltaBoost++;
    }
  }

  prevCO2   = co2;
  prevSmoke = smoke;

  if (gasScore >= 0) {
    gasScore += deltaBoost;
    if (gasScore > 6) gasScore = 6;
  }

  // --- Combine PM + gas score ---
  int overallScore = max(pmScore, gasScore);

  if (overallScore < 0) {
    // No info from PM or gases
    return "Unknown";
  }

  switch (overallScore) {
    case 0: return "Good";
    case 1: return "Moderate";
    case 2: return "Unhealthy for Sensitive Groups";
    case 3: return "Unhealthy";
    case 4: return "Very Unhealthy";
    case 5: return "Hazardous";
    default: return "Severe";
  }
}


// ================= LOOP =================
void loop() {
  // keep web server responsive
  server.handleClient();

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
  int raw = analogRead(dustPin);
  float voltage = raw * (3.3 / 4095.0);

  if (!baselineInit) { baselineVoltage = voltage; baselineInit = true; }

  baselineVoltage = (1 - BASELINE_ALPHA) * baselineVoltage + BASELINE_ALPHA * voltage;

  float deltaV = voltage - baselineVoltage;
  if (deltaV < 0) deltaV = 0;

  const float UG_PER_VOLT = 200.0;
  float dustInstant = deltaV * UG_PER_VOLT;

  smoothedDust = (1 - MEASURE_ALPHA) * smoothedDust + MEASURE_ALPHA * dustInstant;

  float pm25 = smoothedDust * 0.65;
  float pm10 = smoothedDust * 1.35;

  // ---- NEW: compute air quality label and store to global ====
 String airQuality = classifyAirQuality(
    pm25, pm10,
    gasPpm[0], // CO2
    gasPpm[1], // NH3
    gasPpm[2], // NOx
    gasPpm[3], // Alcohol
    gasPpm[4], // Benzene
    gasPpm[5], // Toluene
    gasPpm[6]  // Smoke
);

  g_airQuality = airQuality;

  // ---- UPDATE GLOBALS FOR WEB (NEW) ----
  g_humidity    = humidity;
  g_temperature = temperature;
  g_co2         = gasPpm[0];
  g_nh3         = gasPpm[1];
  g_nox         = gasPpm[2];
  g_alcohol     = gasPpm[3];
  g_benzene     = gasPpm[4];
  g_toluene     = gasPpm[5];
  g_smoke       = gasPpm[6];
  g_mq135_raw   = mq135_ppm_raw;
  g_dust        = smoothedDust;
  g_pm25        = pm25;
  g_pm10        = pm10;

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
  Serial.print(pm10, 1);            Serial.print(",");

  // append Air Quality label at end WITHOUT removing anything
  Serial.println(airQuality);

  // Note: CSV header printed earlier remains unchanged. If you want the label in CSV,
  // you can append it after pm10 print (keeps original prints intact).
  // For now the Air Quality label is available via the /data JSON endpoint and web UI.

  delay(1000);
}