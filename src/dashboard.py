# LEGACY: dashboard of the original application. It displays the firmware outputs and the predictions of the
# models in models/, which were trained with a leaky protocol (see models/README.md). The "AQI" shown is
# computed from the uncalibrated PM2.5-equivalent value with the pre-2024 U.S. EPA breakpoints; it is a
# nominal indicator, not a certified AQI.
import os
import time
import pickle
import joblib
import serial
import numpy as np
from collections import deque

import tkinter as tk
from tkinter import ttk, font

from tensorflow.keras.models import load_model

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Trained models live in ../models relative to this script
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

# ========= CONFIGURE THIS =========
PORT = "COM7"      # Change to your serial port
BAUD = 115200
SEQ_LEN = 20
REFRESH_MS = 1000       # GUI refresh interval in ms
AQI_HISTORY_MINUTES = 60
WINDOW_WIDTH = 1200
WINDOW_HEIGHT = 800
# ==================================


# ---------- AQI from PM2.5 (US-like scale) ----------
AQI_BREAKPOINTS_PM25 = [
    (0.0,   12.0,   0,   50),
    (12.1,  35.4,  51,  100),
    (35.5,  55.4, 101,  150),
    (55.5, 150.4, 151,  200),
    (150.5,250.4, 201,  300),
    (250.5,350.4, 301,  400),
    (350.5,500.4, 401,  500),
]


def compute_aqi_pm25(pm25):
    """Compute AQI from PM2.5 via linear interpolation."""
    for c_low, c_high, aqi_low, aqi_high in AQI_BREAKPOINTS_PM25:
        if c_low <= pm25 <= c_high:
            return ((aqi_high - aqi_low) / (c_high - c_low)) * (pm25 - c_low) + aqi_low
    return 500.0


def aqi_category(aqi):
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Moderate"
    elif aqi <= 150:
        return "Unhealthy for Sensitive Groups"
    elif aqi <= 200:
        return "Unhealthy"
    elif aqi <= 300:
        return "Very Unhealthy"
    else:
        return "Hazardous"


class AirQualityDashboard(tk.Tk):
    FEATURE_NAMES = [
        "Humidity", "Temperature", "CO2_ppm", "NH3_ppm", "NOX_ppm",
        "Alcohol_ppm", "Benzene_ppm", "Toluene_ppm", "Smoke_ppm",
        "MQ135_ppm_raw", "Dust", "PM2.5", "PM10"
    ]

    SEVERITY_ORDER = {
        "Good": 0,
        "Moderate": 1,
        "Unhealthy for Sensitive Groups": 2,
        "Unhealthy": 3,
        "Very Unhealthy": 4,
        "Hazardous": 5,
        "Severe": 6
    }

    SEVERITY_COLOR = {
        "Good": "#4CAF50",
        "Moderate": "#FFC107",
        "Unhealthy for Sensitive Groups": "#FF9800",
        "Unhealthy": "#F44336",
        "Very Unhealthy": "#9C27B0",
        "Hazardous": "#880E4F",
        "Severe": "#000000"
    }

    BG = "#111214"
    CARD_BG = "#1C1C1E"
    MUTED = "#Bfbfbf"
    ACCENT = "#2EA3F2"

    def __init__(self):
        super().__init__()

        self.title("Real-Time Air Quality Monitor · Hybrid ML + DL")
        self.geometry(f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}")
        self.configure(bg=self.BG)

        # ---- Load models ----
        self.xgb_model = pickle.load(open(os.path.join(MODELS_DIR, "xgb_air_quality_model.pkl"), "rb"))
        self.label_encoder = pickle.load(open(os.path.join(MODELS_DIR, "air_quality_label_encoder.pkl"), "rb"))
        self.lstm_model = load_model(os.path.join(MODELS_DIR, "lstm_air_quality_forecast.h5"))
        self.lstm_scaler = joblib.load(os.path.join(MODELS_DIR, "lstm_feature_scaler.pkl"))

        # History for LSTM
        self.history_features = deque(maxlen=SEQ_LEN)

        # AQI history (for chart & 1h avg)
        max_points = int((AQI_HISTORY_MINUTES * 60 * 1000) / REFRESH_MS)
        self.aqi_values = deque(maxlen=max_points)

        # serial
        self.ser = None
        self._init_serial()

        # fonts and styles
        self._init_styles()

        # Build UI
        self._build_ui()

        # update loop
        self.after(REFRESH_MS, self.update_loop)

    # ---------- Serial ----------
    def _init_serial(self):
        try:
            self.ser = serial.Serial(PORT, BAUD, timeout=2)
            time.sleep(2)
            self.serial_status = f"Connected to {PORT}"
        except Exception as e:
            self.ser = None
            self.serial_status = f"Serial error: {e}"

    # ---------- UI style ----------
    def _init_styles(self):
        default_font = font.nametofont("TkDefaultFont")
        default_font.configure(size=10, family="Segoe UI")

        self.header_font = ("Segoe UI", 18, "bold")
        self.banner_font = ("Segoe UI", 28, "bold")
        self.banner_small = ("Segoe UI", 16, "bold")
        self.mono_small = ("Consolas", 9)

        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background=self.BG)
        style.configure("Card.TLabelframe", background=self.CARD_BG, foreground="white", borderwidth=0)
        style.configure("Card.TLabel", background=self.CARD_BG, foreground="white")
        style.configure("Header.TLabel", background=self.BG, foreground="white", font=self.header_font)
        style.configure("Small.TLabel", background=self.CARD_BG, foreground=self.MUTED)
        style.configure("Accent.TLabel", background=self.BG, foreground=self.ACCENT)
        style.configure("TButton", background=self.ACCENT)

    def rounded_card(self, parent, text=None, padx=10, pady=10):
        frame = ttk.Labelframe(parent, text=text or "", padding=(padx, pady), style="Card.TLabelframe")
        return frame

    def set_banner_color(self, widget, label_text):
        color = self.SEVERITY_COLOR.get(label_text, "#3C3C3C")
        widget.configure(bg=color)

    # ---------- Label decoding ----------
    def decode_label_from_idx(self, idx):
        le = self.label_encoder
        if hasattr(le, "inverse_transform"):
            return le.inverse_transform([idx])[0]
        try:
            return le[int(idx)]
        except Exception:
            return str(idx)

    def decode_label_array(self, y):
        le = self.label_encoder
        if hasattr(le, "inverse_transform"):
            return le.inverse_transform(y)[0]
        try:
            if isinstance(y, (list, np.ndarray)):
                return le[int(y[0])]
            return le[int(y)]
        except Exception:
            return str(y)

    # ---------- forecasting helpers ----------
    def forecast_aqi_linear(self, minutes_ahead: float):
        """
        Forecast AQI minutes_ahead using a 1D linear regression
        on recent AQI history. Returns float or None.
        """
        n = len(self.aqi_values)
        if n < 6:
            return None

        max_window = min(100, n)
        y = np.array(list(self.aqi_values)[-max_window:], dtype=float)
        x = np.arange(len(y), dtype=float)

        try:
            m, b = np.polyfit(x, y, deg=1)
        except Exception:
            return None

        steps_per_minute = (60_000 // REFRESH_MS)
        steps_ahead = minutes_ahead * steps_per_minute
        x_future = x[-1] + steps_ahead
        y_future = m * x_future + b
        y_future = max(0.0, min(500.0, y_future))
        return y_future

    def forecast_aqi_series(self, minutes_ahead=30):
        """
        Produce a short multi-step forecast using linear extrapolation
        Returns times (minutes ahead) and predicted values + lower/upper bands.
        """
        n = len(self.aqi_values)
        if n < 6:
            return None, None, None, None

        y = np.array(list(self.aqi_values)[-min(200, n):], dtype=float)
        x = np.arange(len(y), dtype=float)

        try:
            m, b = np.polyfit(x, y, deg=1)
        except Exception:
            return None, None, None, None

        steps_per_minute = (60_000 // REFRESH_MS)
        total_steps = int(minutes_ahead * steps_per_minute)
        if total_steps <= 0:
            return None, None, None, None

        steps = np.arange(1, total_steps + 1)
        times = steps / steps_per_minute  # minutes ahead
        last_x = x[-1]
        preds = m * (last_x + steps) + b
        preds = np.clip(preds, 0.0, 500.0)

        residuals = y - (m * x + b)
        std = np.std(residuals) if len(residuals) > 1 else 1.0
        lower = np.clip(preds - 1.5 * std, 0.0, 500.0)
        upper = np.clip(preds + 1.5 * std, 0.0, 500.0)
        return times, preds, lower, upper

    # ---------- Build UI ----------
    def _build_ui(self):
        # header
        top = ttk.Frame(self, padding=(12, 8), style="TFrame")
        top.pack(fill="x", side="top")

        title = ttk.Label(top, text="Real-Time Air Quality Monitor", style="Header.TLabel")
        title.pack(side="left", padx=(8, 0))

        self.status_label = ttk.Label(top, text=f"Status: {self.serial_status}", style="Small.TLabel")
        self.status_label.pack(side="right", padx=(0, 8))

        # main columns
        main = ttk.Frame(self, padding=12, style="TFrame")
        main.pack(fill="both", expand=True)

        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=2)
        main.rowconfigure(0, weight=1)

        # left: sensors + trend
        left = ttk.Frame(main, style="TFrame")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        # right: big visuals
        right = ttk.Frame(main, style="TFrame")
        right.grid(row=0, column=1, sticky="nsew", padx=(8, 0))

        left.rowconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)

        # SENSOR CARD
        self.sensor_card = self.rounded_card(left, text="Sensors")
        self.sensor_card.pack(fill="both", expand=True, pady=(0, 8))

        self.sensor_labels = {}
        for i, name in enumerate(self.FEATURE_NAMES):
            r = i // 2
            c = (i % 2) * 2
            lbl = ttk.Label(self.sensor_card, text=f"{name}:", style="Card.TLabel")
            lbl.grid(row=r, column=c, sticky="w", padx=6, pady=6)
            val = ttk.Label(self.sensor_card, text="--", style="Card.TLabel")
            val.grid(row=r, column=c + 1, sticky="e", padx=6, pady=6)
            self.sensor_labels[name] = val

        # TREND / RAW card
        self.trend_card = self.rounded_card(left, text="Trend & Raw")
        self.trend_card.pack(fill="both", expand=True)

        self.trend_var = tk.StringVar(value="Waiting for data...")
        ttk.Label(self.trend_card, textvariable=self.trend_var, style="Card.TLabel", wraplength=300).pack(anchor="w", padx=8, pady=6)

        self.raw_var = tk.StringVar(value="")
        ttk.Label(self.trend_card, textvariable=self.raw_var, style="Small.TLabel", font=self.mono_small).pack(anchor="w", padx=8, pady=(0, 6))

        # RIGHT: top row - current and forecast banners
        right_top = ttk.Frame(right, style="TFrame")
        right_top.pack(fill="x", pady=(0, 8))

        # Current big banner card
        self.current_card = self.rounded_card(right_top, text="Current Air Quality (XGBoost)")
        self.current_card.pack(fill="x", padx=(0, 8), side="left", expand=True)

        self.current_label_var = tk.StringVar(value="--")
        self.current_conf_var = tk.StringVar(value="--")
        self.current_banner = tk.Label(self.current_card, textvariable=self.current_label_var,
                                       font=self.banner_font, bg=self.CARD_BG, fg="white", bd=0,
                                       height=2)
        self.current_banner.pack(fill="x", padx=6, pady=(6, 4))

        # top-3 probabilities bars
        self.prob_frame = ttk.Frame(self.current_card, style="TFrame")
        self.prob_frame.pack(fill="x", padx=6, pady=(4, 6))
        self.prob_labels = [ttk.Label(self.prob_frame, text="--", style="Card.TLabel") for _ in range(3)]
        self.prob_bars = []
        for i in range(3):
            row = ttk.Frame(self.prob_frame, style="TFrame")
            row.pack(fill="x", pady=2)
            lbl = ttk.Label(row, text="Class", width=26, style="Card.TLabel")
            lbl.pack(side="left")
            bar_canvas = tk.Canvas(row, height=12, bg=self.CARD_BG, highlightthickness=0)
            bar_canvas.pack(side="left", fill="x", expand=True, padx=(6, 0))
            self.prob_labels[i] = lbl
            self.prob_bars.append(bar_canvas)
        ttk.Label(self.current_card, textvariable=self.current_conf_var, style="Small.TLabel").pack(anchor="w", padx=6, pady=(4, 8))

        # Forecast card (next reading)
        self.forecast_card = self.rounded_card(right_top, text="Forecast (Next Reading - LSTM)")
        self.forecast_card.pack(fill="x", side="right", expand=True)

        self.forecast_label_var = tk.StringVar(value="--")
        self.forecast_banner = tk.Label(self.forecast_card, textvariable=self.forecast_label_var,
                                        font=self.banner_small, bg=self.CARD_BG, fg="white", bd=0, height=2)
        self.forecast_banner.pack(fill="x", padx=6, pady=(6, 6))
        self.forecast_conf_var = tk.StringVar(value="--")
        ttk.Label(self.forecast_card, textvariable=self.forecast_conf_var, style="Small.TLabel").pack(anchor="w", padx=6, pady=(0, 6))

        # RIGHT BOTTOM: extended AQI chart + gauge + numeric forecasts
        right_bottom = ttk.Frame(right, style="TFrame")
        right_bottom.pack(fill="both", expand=True)

        right_bottom.columnconfigure(0, weight=2)
        right_bottom.columnconfigure(1, weight=1)

        # AQI card (extended trend + forecast)
        self.aqi_card = self.rounded_card(right_bottom, text="AQI History & 30-min Forecast")
        self.aqi_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8), pady=(0, 8))

        metric_frame = ttk.Frame(self.aqi_card, style="TFrame")
        metric_frame.pack(fill="x", padx=6, pady=(6, 2))
        self.aqi_now_var = tk.StringVar(value="AQI (now): --")
        self.aqi_1h_var = tk.StringVar(value=f"AQI (last ~{AQI_HISTORY_MINUTES} min): --")
        self.aqi_cat_var = tk.StringVar(value="Category: --")
        ttk.Label(metric_frame, textvariable=self.aqi_now_var, style="Card.TLabel").pack(anchor="w")
        ttk.Label(metric_frame, textvariable=self.aqi_1h_var, style="Card.TLabel").pack(anchor="w")
        ttk.Label(metric_frame, textvariable=self.aqi_cat_var, style="Card.TLabel").pack(anchor="w")

        # Matplotlib figure - single extended axis
        fig = Figure(figsize=(6, 3.2), dpi=100)
        self.ax_aqi = fig.add_subplot(111)
        self.ax_aqi.set_title("Observed AQI (left) + Forecast (right)")
        self.ax_aqi.set_xlabel("Time (steps / future)")
        self.ax_aqi.set_ylabel("AQI")
        self.ax_aqi.grid(True, alpha=0.3)

        # background AQI bands for severity levels (light tint)
        bands = [
            (0, 50,  "Good"),
            (50, 100, "Moderate"),
            (100, 150, "Unhealthy for SG"),
            (150, 200, "Unhealthy"),
            (200, 300, "Very Unhealthy"),
            (300, 500, "Hazardous"),
        ]
        for low, high, name in bands:
            color = self.SEVERITY_COLOR.get(aqi_category((low + high) / 2), "#444444")
            self.ax_aqi.axhspan(low, high, facecolor=color, alpha=0.04, zorder=0)

        self.aqi_line, = self.ax_aqi.plot([], [], lw=2, label="Observed")
        self.aqi_fore_line, = self.ax_aqi.plot([], [], lw=2, linestyle="--", label="Forecast")
        self.aqi_fore_band = None
        self.ax_aqi.legend(loc="upper left", fontsize=8)

        self.fig_canvas = FigureCanvasTkAgg(fig, master=self.aqi_card)
        self.fig_canvas.get_tk_widget().pack(fill="both", expand=True, padx=6, pady=6)

        # right side: gauge + numeric forecasts
        self.gauge_card = self.rounded_card(right_bottom, text="AQI Gauge & Short-Term Forecasts")
        self.gauge_card.grid(row=0, column=1, sticky="nsew", pady=(0, 8))

        self.gauge_canvas = tk.Canvas(self.gauge_card, height=220, bg=self.CARD_BG, highlightthickness=0)
        self.gauge_canvas.pack(fill="both", expand=False, padx=6, pady=8)

        self.aqi_1min_var = tk.StringVar(value="AQI (1 min): --")
        self.aqi_30min_var = tk.StringVar(value="AQI (30 min): --")
        ttk.Label(self.gauge_card, textvariable=self.aqi_1min_var, style="Card.TLabel").pack(anchor="w", padx=8)
        ttk.Label(self.gauge_card, textvariable=self.aqi_30min_var, style="Card.TLabel").pack(anchor="w", padx=8, pady=(0, 6))

        bottom_actions = ttk.Frame(self, padding=8, style="TFrame")
        bottom_actions.pack(fill="x", side="bottom")
        ttk.Label(bottom_actions, text="Forecast: linear trend from recent AQI · Models load from local files.", style="Small.TLabel").pack(side="left")

    # ---------- gauge drawing ----------
    def draw_gauge(self, canvas, aqi_value):
        canvas.delete("all")
        w = int(canvas.winfo_width() or 600)
        h = int(canvas.winfo_height() or 220)
        cx = w // 2
        cy = int(h * 0.75)
        r = min(w, h) * 0.45

        # background arc
        canvas.create_arc(cx - r, cy - r, cx + r, cy + r, start=180, extent=180,
                          style="arc", width=18, outline="#333333")

        pct = max(0.0, min(1.0, aqi_value / 500.0))
        sweep = int(180 * pct)

        cat = aqi_category(aqi_value)
        color = self.SEVERITY_COLOR.get(cat, "#FFFFFF")

        canvas.create_arc(cx - r, cy - r, cx + r, cy + r, start=180, extent=sweep,
                          style="arc", width=18, outline=color)

        canvas.create_text(cx, cy - int(r * 0.4), text=f"{int(aqi_value)}",
                           font=("Segoe UI", 28, "bold"), fill="white")
        canvas.create_text(cx, cy - int(r * 0.15), text=f"{cat}",
                           font=("Segoe UI", 10), fill=self.MUTED)

    # ---------- update loop ----------
    def update_loop(self):
        try:
            if self.ser is None:
                self._init_serial()
                self.status_label.configure(text=f"Status: {self.serial_status}")

            if self.ser is not None:
                line = self.ser.readline().decode(errors="ignore").strip()
            else:
                line = ""

            if not line:
                self.after(REFRESH_MS, self.update_loop)
                return

            self.raw_var.set(f"Raw: {line}")

            parts = line.split(',')
            if len(parts) != len(self.FEATURE_NAMES):
                self.raw_var.set(f"Bad line ({len(parts)} vals): {line}")
                self.after(REFRESH_MS, self.update_loop)
                return

            values = list(map(float, parts))

            # sensor labels
            for name, val in zip(self.FEATURE_NAMES, values):
                self.sensor_labels[name].configure(text=f"{val:.2f}")

            X_current = np.array(values, dtype=float).reshape(1, -1)

            # XGBoost current prediction
            y_pred = self.xgb_model.predict(X_current)
            label_current = self.decode_label_array(y_pred)
            self.current_label_var.set(label_current)
            self.set_banner_color(self.current_banner, label_current)

            if hasattr(self.xgb_model, "predict_proba"):
                probs = self.xgb_model.predict_proba(X_current)[0]
                max_conf = float(np.max(probs))
                self.current_conf_var.set(f"Confidence: {max_conf:.3f}")
                try:
                    classes = (self.label_encoder.classes_
                               if hasattr(self.label_encoder, "classes_")
                               else np.arange(len(probs)))
                    top_idx = np.argsort(probs)[::-1][:3]
                    for i, bi in enumerate(top_idx):
                        classname = classes[bi]
                        score = probs[bi]
                        self.prob_labels[i].configure(text=f"{classname} ({score:.2f})")
                        canvas = self.prob_bars[i]
                        canvas.delete("all")
                        w = int(canvas.winfo_width() or 200)
                        h = int(canvas.winfo_height() or 12)
                        fillw = int(w * score)
                        canvas.create_rectangle(0, 0, fillw, h, fill=self.ACCENT, width=0)
                        canvas.create_rectangle(fillw, 0, w, h, fill=self.CARD_BG, width=0)
                except Exception:
                    pass
            else:
                self.current_conf_var.set("Confidence: N/A")
                for c in self.prob_bars:
                    c.delete("all")

            # LSTM forecast
            self.history_features.append(values)
            label_forecast = None
            if len(self.history_features) == SEQ_LEN:
                seq = np.array(self.history_features, dtype=float)
                seq_scaled = self.lstm_scaler.transform(seq)
                seq_scaled = seq_scaled.reshape(1, SEQ_LEN, len(self.FEATURE_NAMES))
                probs_f = self.lstm_model.predict(seq_scaled, verbose=0)[0]
                idx_f = int(np.argmax(probs_f))
                label_forecast = self.decode_label_from_idx(idx_f)
                self.forecast_label_var.set(label_forecast)
                self.forecast_conf_var.set(f"Confidence: {np.max(probs_f):.3f}")
                self.set_banner_color(self.forecast_banner, label_forecast)
            else:
                self.forecast_label_var.set(f"Collecting {len(self.history_features)}/{SEQ_LEN}")
                self.forecast_conf_var.set("Confidence: --")
                self.forecast_banner.configure(bg=self.CARD_BG)

            # AQI metrics
            pm25_idx = self.FEATURE_NAMES.index("PM2.5")
            pm25_val = values[pm25_idx]
            current_aqi = compute_aqi_pm25(pm25_val)
            self.aqi_values.append(current_aqi)

            if len(self.aqi_values) > 0:
                aqi_1h = sum(self.aqi_values) / len(self.aqi_values)
            else:
                aqi_1h = current_aqi

            self.aqi_now_var.set(f"AQI (now): {current_aqi:.1f}")
            self.aqi_1h_var.set(f"AQI (last ~{AQI_HISTORY_MINUTES} min): {aqi_1h:.1f}")
            self.aqi_cat_var.set(f"Category: {aqi_category(current_aqi)}")

            # numeric short-term forecasts
            aqi_1m = self.forecast_aqi_linear(1.0)
            aqi_30m = self.forecast_aqi_linear(30.0)
            if aqi_1m is not None:
                self.aqi_1min_var.set(f"AQI (1 min): {aqi_1m:.1f} ({aqi_category(aqi_1m)})")
            else:
                self.aqi_1min_var.set("AQI (1 min): --")
            if aqi_30m is not None:
                self.aqi_30min_var.set(f"AQI (30 min): {aqi_30m:.1f} ({aqi_category(aqi_30m)})")
            else:
                self.aqi_30min_var.set("AQI (30 min): --")

            # gauge
            self.draw_gauge(self.gauge_canvas, current_aqi)

            # extended trend+forecast line graph
            try:
                y = np.array(list(self.aqi_values), dtype=float)
                self.aqi_line.set_data(range(len(y)), y)

                times, preds, lower, upper = self.forecast_aqi_series(minutes_ahead=30)
                if times is not None:
                    x_obs_len = len(y)
                    x_fore = np.arange(x_obs_len, x_obs_len + len(preds))
                    self.aqi_fore_line.set_data(x_fore, preds)

                    # confidence band
                    if self.aqi_fore_band:
                        self.aqi_fore_band.remove()
                    self.aqi_fore_band = self.ax_aqi.fill_between(
                        x_fore, lower, upper, color=self.ACCENT, alpha=0.15
                    )
                else:
                    self.aqi_fore_line.set_data([], [])
                    if self.aqi_fore_band:
                        self.aqi_fore_band.remove()
                        self.aqi_fore_band = None

                self.ax_aqi.relim()
                self.ax_aqi.autoscale_view()
                self.fig_canvas.draw_idle()
            except Exception:
                pass

            # trend summary (class-based)
            trend_text = "Not enough data..."
            if label_forecast is not None:
                sev_curr = self.SEVERITY_ORDER.get(label_current, 0)
                sev_fore = self.SEVERITY_ORDER.get(label_forecast, 0)
                if sev_fore > sev_curr:
                    trend_text = "⚠ Forecast suggests air quality may get WORSE."
                elif sev_fore < sev_curr:
                    trend_text = "✅ Forecast suggests air quality may IMPROVE."
                else:
                    trend_text = "➖ Forecast suggests air quality may remain STABLE."
            self.trend_var.set(trend_text)

        except Exception as e:
            self.trend_var.set(f"Error: {e}")

        self.after(REFRESH_MS, self.update_loop)

    def on_close(self):
        try:
            if self.ser is not None:
                self.ser.close()
        except Exception:
            pass
        self.destroy()


if __name__ == "__main__":
    app = AirQualityDashboard()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()
