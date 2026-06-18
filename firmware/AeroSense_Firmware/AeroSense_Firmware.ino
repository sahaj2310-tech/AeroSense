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

// ================== WIFI + WEB SERVER (NEW) ==================
#include <WiFi.h>
#include <WebServer.h>

const char* WIFI_SSID     = "YOUR_WIFI_SSID";      // <-- set your network name
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";  // <-- set your network password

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
  json += ",\"sample_ms\":1000";
  json += "}";
  server.send(200, "application/json", json);
}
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
  // ---- GP2Y1014 (dust) ----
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
  Serial.println(pm10, 1);

  delay(1000);
}
