# ============================================================
# INTERACTIVE SOLAR ENERGY PREDICTION DASHBOARD
# 5-Min Sensor | 1-Min Sensor | Day-Ahead Weather+Time (Watts)
# ============================================================

import json
import os
import socket
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import joblib
import numpy as np
import pandas as pd
import plotly

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "morning_evening_data.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
PLOTLY_JS_PATH = os.path.join(
    os.path.dirname(plotly.__file__), "package_data", "plotly.min.js"
)
SITE_LATITUDE_DEG = 18.52
DEFAULT_PORT = 8501


def compute_solar_geometry(minute_of_day: float, month: int, day: int = 15) -> float:
    """Approximate solar elevation angle (deg) from minute of day and month/day."""
    month_starts = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    idx = max(1, min(12, int(month))) - 1
    day_of_year = month_starts[idx] + int(day)
    declination_deg = 23.44 * np.sin(2 * np.pi * (day_of_year - 81) / 365.0)
    hour_angle_deg = (minute_of_day - 720.0) / 4.0
    sin_elev = (
        np.sin(np.deg2rad(SITE_LATITUDE_DEG)) * np.sin(np.deg2rad(declination_deg))
        + np.cos(np.deg2rad(SITE_LATITUDE_DEG))
        * np.cos(np.deg2rad(declination_deg))
        * np.cos(np.deg2rad(hour_angle_deg))
    )
    return float(np.rad2deg(np.arcsin(np.clip(sin_elev, -1.0, 1.0))))


def build_sensor_feature_row(params: dict, panel_type: str) -> dict:
    """Build one feature row matching main.py and main_1min.py."""
    minute_of_day = float(params["minute_of_day"])
    month = int(params["month"])
    session = "Morning" if minute_of_day < 720.0 else "Evening"
    ldr1 = float(params["ldr1_adc"])
    ldr2 = float(params["ldr2_adc"])
    ldr_fixed = float(params["ldr_fixed_adc"])
    servo_angle = float(params["servo_angle_deg"])

    if panel_type == "Tracking":
        panel_ldr = (ldr1 + ldr2) / 2.0
        panel_ldr_max = max(ldr1, ldr2)
        ldr_diff = ldr1 - ldr2
        ldr_ratio = panel_ldr / (ldr_fixed + 1.0)
        servo_cos = float(np.cos(np.deg2rad(servo_angle)))
    else:
        panel_ldr = ldr_fixed
        panel_ldr_max = ldr_fixed
        ldr_diff = 0.0
        ldr_ratio = 1.0
        servo_cos = 1.0

    return {
        "minute_of_day": minute_of_day,
        "tod_sin": float(np.sin(2 * np.pi * minute_of_day / 1440.0)),
        "tod_cos": float(np.cos(2 * np.pi * minute_of_day / 1440.0)),
        "dist_from_noon": abs(minute_of_day - 720.0),
        "solar_elev_deg": compute_solar_geometry(minute_of_day, month),
        "month": month,
        "panel_ldr": panel_ldr,
        "panel_ldr_max": panel_ldr_max,
        "ldr_diff": ldr_diff,
        "ldr_ratio": ldr_ratio,
        "ldr1_adc": ldr1,
        "ldr2_adc": ldr2,
        "ldr_fixed_adc": ldr_fixed,
        "servo_angle_deg": servo_angle,
        "servo_cos": servo_cos,
        "temp_C": float(params["temp_C"]),
        "humidity_percent": float(params["humidity_percent"]),
        "pressure_hPa": float(params["pressure_hPa"]),
        "cloud_cover_percent": float(params["cloud_cover_percent"]),
        "wind_speed_m_s": float(params["wind_speed_m_s"]),
        "session": session,
        "panel_type": panel_type,
    }


def build_dayahead_feature_row(params: dict) -> dict:
    """Build one feature row matching main_weather_dayahead.py."""
    minute_of_day = float(params["minute_of_day"])
    month = int(params["month"])
    session = "Morning" if minute_of_day < 720.0 else "Evening"
    return {
        "minute_of_day": minute_of_day,
        "tod_sin": float(np.sin(2 * np.pi * minute_of_day / 1440.0)),
        "tod_cos": float(np.cos(2 * np.pi * minute_of_day / 1440.0)),
        "dist_from_noon": abs(minute_of_day - 720.0),
        "solar_elev_deg": compute_solar_geometry(minute_of_day, month),
        "month": month,
        "temp_C": float(params["temp_C"]),
        "humidity_percent": float(params["humidity_percent"]),
        "pressure_hPa": float(params["pressure_hPa"]),
        "cloud_cover_percent": float(params["cloud_cover_percent"]),
        "wind_speed_m_s": float(params["wind_speed_m_s"]),
        "session": session,
    }


class SolarAppState:
    """Loads models, evaluation tables, and clean experimental series once."""

    def __init__(self) -> None:
        self.model_5m = joblib.load(os.path.join(MODELS_DIR, "best_solar_model.pkl"))
        self.info_5m = joblib.load(os.path.join(MODELS_DIR, "model_info.pkl"))

        self.model_1m = joblib.load(os.path.join(MODELS_DIR, "best_solar_model_1min.pkl"))
        self.info_1m = joblib.load(os.path.join(MODELS_DIR, "model_info_1min.pkl"))

        self.model_da = joblib.load(
            os.path.join(MODELS_DIR, "best_solar_model_weather_dayahead.pkl")
        )
        self.info_da = joblib.load(
            os.path.join(MODELS_DIR, "model_info_weather_dayahead.pkl")
        )

        self.cmp_5m = pd.read_csv(os.path.join(OUTPUTS_DIR, "model_comparison.csv"))
        self.cmp_1m = pd.read_csv(os.path.join(OUTPUTS_DIR, "model_comparison_1min.csv"))
        self.cmp_res = pd.read_csv(
            os.path.join(OUTPUTS_DIR, "comparison_1min_vs_5min.csv")
        )
        self.cmp_da = pd.read_csv(
            os.path.join(OUTPUTS_DIR, "model_comparison_weather_dayahead.csv")
        )
        self.oof_da = pd.read_csv(
            os.path.join(OUTPUTS_DIR, "oof_predictions_weather_dayahead.csv")
        )

        self.clean_5m, self.clean_1m = self._load_clean_series()
        self.available_dates = sorted(
            set(self.clean_5m["date"].astype(str)).union(
                set(self.clean_1m["date"].astype(str))
            )
        )

    def _load_clean_series(self):
        df = pd.read_csv(DATA_PATH)
        df["timestamp_local"] = pd.to_datetime(df["timestamp_local"], errors="coerce")
        df = df.dropna(subset=["timestamp_local"]).drop_duplicates().copy()
        df["date"] = df["timestamp_local"].dt.date
        df = df[df["session"].isin(["Morning", "Evening"])].copy()

        num_cols = [
            "P_tracked_mW",
            "P_fixed_mW",
            "V_tracked_V",
            "ldr1_adc",
            "ldr2_adc",
            "ldr_fixed_adc",
            "servo_angle_deg",
            "temp_C",
            "humidity_percent",
            "pressure_hPa",
            "cloud_cover_percent",
            "wind_speed_m_s",
        ]
        for c in num_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        for c in ["P_tracked_mW", "P_fixed_mW"]:
            df.loc[df[c] < 0, c] = np.nan

        df["minute_of_day"] = (
            df["timestamp_local"].dt.hour * 60.0
            + df["timestamp_local"].dt.minute
            + df["timestamp_local"].dt.second / 60.0
        )

        frames = []
        for freq in ["5min", "1min"]:
            d = df.copy()
            d["time_bin"] = d["timestamp_local"].dt.floor(freq)
            agg = (
                d.groupby(["date", "time_bin", "session"])[
                    ["minute_of_day"] + num_cols
                ]
                .median()
                .reset_index()
            )
            agg["tracked_clean_mW"] = np.where(
                agg["P_tracked_mW"].notna()
                & (agg["V_tracked_V"] > 0.5)
                & ~((agg["ldr1_adc"] > 450) & (agg["P_tracked_mW"] < 2.0)),
                agg["P_tracked_mW"],
                np.nan,
            )
            agg["fixed_clean_mW"] = np.where(
                agg["P_fixed_mW"].notna()
                & ~((agg["ldr_fixed_adc"] > 350) & (agg["P_fixed_mW"] < 1.0)),
                agg["P_fixed_mW"],
                np.nan,
            )
            frames.append(agg)
        return frames[0], frames[1]

    def summary_payload(self) -> dict:
        return {
            "info_5m": self.info_5m,
            "info_1m": self.info_1m,
            "info_da": self.info_da,
            "cmp_5m": self.cmp_5m.to_dict(orient="records"),
            "cmp_1m": self.cmp_1m.to_dict(orient="records"),
            "cmp_res": self.cmp_res.to_dict(orient="records"),
            "cmp_da": self.cmp_da.to_dict(orient="records"),
            "oof_da": self.oof_da.to_dict(orient="records"),
            "dates": self.available_dates,
        }

    def predict(self, payload: dict) -> dict:
        mode = payload.get("mode", "5min")
        minute_of_day = float(payload["minute_of_day"])
        month = int(payload["month"])
        solar_elev = compute_solar_geometry(minute_of_day, month)

        if mode in ("5min", "1min"):
            model = self.model_5m if mode == "5min" else self.model_1m
            trk_row = build_sensor_feature_row(payload, "Tracking")
            fix_row = build_sensor_feature_row(payload, "Fixed")
            preds = np.clip(model.predict(pd.DataFrame([trk_row, fix_row])), 0.0, None)
            p_trk = float(preds[0])
            p_fix = float(preds[1])

            # Sweep morning + evening windows under the same weather/LDR conditions
            sweep_mins = list(range(480, 661, 10)) + list(range(900, 1081, 10))
            sweep_rows = []
            for m_val in sweep_mins:
                p_copy = dict(payload, minute_of_day=m_val)
                sweep_rows.append(build_sensor_feature_row(p_copy, "Tracking"))
                sweep_rows.append(build_sensor_feature_row(p_copy, "Fixed"))
            sweep_preds = np.clip(model.predict(pd.DataFrame(sweep_rows)), 0.0, None)
            sweep_labels = [f"{m // 60:02d}:{m % 60:02d}" for m in sweep_mins]
            return {
                "mode": mode,
                "tracked_mW": p_trk,
                "fixed_mW": p_fix,
                "gain_pct": ((p_trk - p_fix) / p_fix * 100.0) if p_fix > 0.05 else None,
                "solar_elev_deg": solar_elev,
                "session": "Morning" if minute_of_day < 720 else "Evening",
                "sweep_times": sweep_labels,
                "sweep_tracked": [float(v) for v in sweep_preds[0::2]],
                "sweep_fixed": [float(v) for v in sweep_preds[1::2]],
            }

        # Day-ahead mode (weather + time only, static panel scaled to Watts)
        base_scale = float(self.info_da.get("mw_to_scaled_watts", 5.0))
        custom_scale = float(payload.get("scale_w_per_mw", base_scale))
        ratio = custom_scale / base_scale

        row = build_dayahead_feature_row(payload)
        pred_base_w = float(np.clip(self.model_da.predict(pd.DataFrame([row])), 0.0, None)[0])
        pred_scaled_w = pred_base_w * ratio
        pred_raw_mw = pred_base_w / base_scale

        sweep_mins = list(range(480, 661, 10)) + list(range(900, 1081, 10))
        sweep_rows = [
            build_dayahead_feature_row(dict(payload, minute_of_day=m_val))
            for m_val in sweep_mins
        ]
        sweep_preds_w = (
            np.clip(self.model_da.predict(pd.DataFrame(sweep_rows)), 0.0, None) * ratio
        )
        sweep_labels = [f"{m // 60:02d}:{m % 60:02d}" for m in sweep_mins]

        return {
            "mode": "dayahead",
            "power_W": pred_scaled_w,
            "raw_mW": pred_raw_mw,
            "scale_w_per_mw": custom_scale,
            "solar_elev_deg": solar_elev,
            "session": "Morning" if minute_of_day < 720 else "Evening",
            "sweep_times": sweep_labels,
            "sweep_power_W": [float(v) for v in sweep_preds_w],
        }

    def date_profile(self, date_str: str) -> dict:
        def prep(df_sub, model, mode_label):
            sub = df_sub[df_sub["date"].astype(str) == date_str].sort_values("time_bin")
            if sub.empty:
                return {"times": [], "actual_tracked": [], "pred_tracked": [], "actual_fixed": [], "pred_fixed": []}

            trk_rows, fix_rows = [], []
            for _, r in sub.iterrows():
                p = {
                    "minute_of_day": r["minute_of_day"],
                    "month": pd.Timestamp(r["time_bin"]).month,
                    "ldr1_adc": r["ldr1_adc"] if pd.notna(r["ldr1_adc"]) else 600.0,
                    "ldr2_adc": r["ldr2_adc"] if pd.notna(r["ldr2_adc"]) else 550.0,
                    "ldr_fixed_adc": r["ldr_fixed_adc"] if pd.notna(r["ldr_fixed_adc"]) else 500.0,
                    "servo_angle_deg": r["servo_angle_deg"] if pd.notna(r["servo_angle_deg"]) else 0.0,
                    "temp_C": r["temp_C"] if pd.notna(r["temp_C"]) else 32.0,
                    "humidity_percent": r["humidity_percent"] if pd.notna(r["humidity_percent"]) else 28.0,
                    "pressure_hPa": r["pressure_hPa"] if pd.notna(r["pressure_hPa"]) else 1011.0,
                    "cloud_cover_percent": r["cloud_cover_percent"] if pd.notna(r["cloud_cover_percent"]) else 30.0,
                    "wind_speed_m_s": r["wind_speed_m_s"] if pd.notna(r["wind_speed_m_s"]) else 2.0,
                }
                trk_rows.append(build_sensor_feature_row(p, "Tracking"))
                fix_rows.append(build_sensor_feature_row(p, "Fixed"))

            p_trk = np.clip(model.predict(pd.DataFrame(trk_rows)), 0.0, None)
            p_fix = np.clip(model.predict(pd.DataFrame(fix_rows)), 0.0, None)
            return {
                "mode": mode_label,
                "times": [pd.Timestamp(t).strftime("%H:%M") for t in sub["time_bin"]],
                "actual_tracked": [None if pd.isna(v) else float(v) for v in sub["tracked_clean_mW"]],
                "pred_tracked": [float(v) for v in p_trk],
                "actual_fixed": [None if pd.isna(v) else float(v) for v in sub["fixed_clean_mW"]],
                "pred_fixed": [float(v) for v in p_fix],
            }

        return {
            "date": date_str,
            "data_5m": prep(self.clean_5m, self.model_5m, "5min"),
            "data_1m": prep(self.clean_1m, self.model_1m, "1min"),
        }


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Solar Energy Prediction Dashboard</title>
  <script src="/plotly.min.js"></script>
  <style>
    :root {
      --bg: #0b1120;
      --panel: #111827;
      --panel-2: #1e293b;
      --border: #283548;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --blue: #38bdf8;
      --green: #34d399;
      --amber: #fbbf24;
      --purple: #a78bfa;
      --rose: #fb7185;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      background: linear-gradient(135deg, #0f172a 0%, #172554 100%);
      border-bottom: 1px solid var(--border);
      padding: 20px 28px;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
    }
    header h1 { margin: 0; font-size: 1.4rem; font-weight: 700; letter-spacing: 0.2px; }
    header p { margin: 4px 0 0; color: var(--muted); font-size: 0.9rem; }
    .badge-row { display: flex; gap: 8px; flex-wrap: wrap; }
    .badge {
      background: rgba(56, 189, 248, 0.14);
      color: var(--blue);
      border: 1px solid rgba(56, 189, 248, 0.35);
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 600;
    }
    .container { max-width: 1400px; margin: 0 auto; padding: 20px 24px 48px; }
    .tabs {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      margin-bottom: 20px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 12px;
    }
    .tab-btn {
      background: var(--panel);
      color: var(--muted);
      border: 1px solid var(--border);
      padding: 10px 18px;
      border-radius: 10px;
      cursor: pointer;
      font-size: 0.92rem;
      font-weight: 600;
      transition: all 0.15s ease;
    }
    .tab-btn:hover { color: var(--text); border-color: var(--blue); }
    .tab-btn.active {
      background: rgba(56, 189, 248, 0.16);
      color: var(--blue);
      border-color: var(--blue);
    }
    .tab-pane { display: none; }
    .tab-pane.active { display: block; }
    .kpi-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }
    .kpi {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
    }
    .kpi .label { color: var(--muted); font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.5px; }
    .kpi .val { font-size: 1.65rem; font-weight: 700; margin: 6px 0 4px; }
    .kpi .sub { color: var(--muted); font-size: 0.82rem; }
    .grid-2 {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 16px;
      margin-bottom: 20px;
    }
    .split-layout {
      display: grid;
      grid-template-columns: 380px 1fr;
      gap: 18px;
      align-items: start;
    }
    @media (max-width: 980px) {
      .split-layout { grid-template-columns: 1fr; }
      .grid-2 { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
      margin-bottom: 16px;
    }
    .card h2, .card h3 { margin: 0 0 12px; font-size: 1.05rem; }
    .controls { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    .ctrl-full { grid-column: 1 / -1; }
    label.field { display: flex; flex-direction: column; gap: 5px; font-size: 0.82rem; color: var(--muted); }
    input, select {
      background: var(--panel-2);
      border: 1px solid var(--border);
      color: var(--text);
      padding: 8px 10px;
      border-radius: 8px;
      font-size: 0.9rem;
      width: 100%;
    }
    input[type="range"] { padding: 0; accent-color: var(--blue); }
    .preset-row { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
    .preset-btn {
      background: var(--panel-2);
      color: var(--text);
      border: 1px solid var(--border);
      padding: 6px 10px;
      border-radius: 8px;
      cursor: pointer;
      font-size: 0.78rem;
    }
    .preset-btn:hover { border-color: var(--amber); color: var(--amber); }
    .pred-banner {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 12px;
      margin-bottom: 16px;
    }
    .pred-box {
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
    }
    .pred-box .ptitle { font-size: 0.78rem; color: var(--muted); }
    .pred-box .pval { font-size: 1.45rem; font-weight: 700; margin-top: 4px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
    th, td { padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; }
    th { color: var(--muted); font-weight: 600; font-size: 0.8rem; text-transform: uppercase; }
    tr:hover td { background: rgba(255,255,255,0.02); }
    .chart-box { width: 100%; min-height: 360px; }
    .note { color: var(--muted); font-size: 0.82rem; margin-top: 8px; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Solar Energy Prediction Dashboard</h1>
      <p>Interactive comparison & live inference across 5-Minute, 1-Minute, and Day-Ahead (Weather+Time) pipelines</p>
    </div>
    <div class="badge-row">
      <span class="badge">5-Fold GroupKFold by Date</span>
      <span class="badge">10 Experiment Dates</span>
      <span class="badge">Tracking vs. Static PV</span>
    </div>
  </header>

  <div class="container">
    <div class="tabs">
      <button class="tab-btn active" onclick="switchTab('overview', this)">Overview & Paper Comparison</button>
      <button class="tab-btn" onclick="switchTab('tab5m', this)">5-Min Prediction (Sensor+Weather)</button>
      <button class="tab-btn" onclick="switchTab('tab1m', this)">1-Min Prediction (Sensor+Weather)</button>
      <button class="tab-btn" onclick="switchTab('tabda', this)">Day-Ahead Forecast (Weather+Time)</button>
      <button class="tab-btn" onclick="switchTab('tabdates', this)">Experiment Date Explorer</button>
    </div>

    <!-- OVERVIEW TAB -->
    <div id="overview" class="tab-pane active">
      <div class="kpi-grid" id="overview-kpis"></div>
      <div class="grid-2">
        <div class="card">
          <h3>1-Min vs 5-Min Model Comparison (R² Score)</h3>
          <div id="chart-ov-r2" class="chart-box"></div>
        </div>
        <div class="card">
          <h3>1-Min vs 5-Min Model Comparison (MAE in mW)</h3>
          <div id="chart-ov-mae" class="chart-box"></div>
        </div>
      </div>
      <div class="card">
        <h3>Resolution Comparison Table (5-Min vs 1-Min)</h3>
        <div id="table-res"></div>
      </div>
    </div>

    <!-- 5-MIN TAB -->
    <div id="tab5m" class="tab-pane">
      <div class="split-layout">
        <div class="card">
          <h3>5-Min Live Inputs (Sensor + Weather)</h3>
          <div class="preset-row">
            <button class="preset-btn" onclick="applySensorPreset('5m', 'sunny_morn')">Sunny Morning</button>
            <button class="preset-btn" onclick="applySensorPreset('5m', 'bright_eve')">Bright Evening</button>
            <button class="preset-btn" onclick="applySensorPreset('5m', 'cloudy_eve')">Cloudy Evening</button>
          </div>
          <div class="controls" id="ctrl-5m"></div>
        </div>
        <div>
          <div class="pred-banner" id="pred-5m-banner"></div>
          <div class="card">
            <h3>Predicted Daily Profile Under Current Conditions (5-Min Model)</h3>
            <div id="chart-5m-sweep" class="chart-box"></div>
          </div>
          <div class="card">
            <h3>5-Min Model Benchmark</h3>
            <div id="table-5m"></div>
          </div>
        </div>
      </div>
    </div>

    <!-- 1-MIN TAB -->
    <div id="tab1m" class="tab-pane">
      <div class="split-layout">
        <div class="card">
          <h3>1-Min Live Inputs (Sensor + Weather)</h3>
          <div class="preset-row">
            <button class="preset-btn" onclick="applySensorPreset('1m', 'sunny_morn')">Sunny Morning</button>
            <button class="preset-btn" onclick="applySensorPreset('1m', 'bright_eve')">Bright Evening</button>
            <button class="preset-btn" onclick="applySensorPreset('1m', 'cloudy_eve')">Cloudy Evening</button>
          </div>
          <div class="controls" id="ctrl-1m"></div>
        </div>
        <div>
          <div class="pred-banner" id="pred-1m-banner"></div>
          <div class="card">
            <h3>Predicted Daily Profile Under Current Conditions (1-Min Model)</h3>
            <div id="chart-1m-sweep" class="chart-box"></div>
          </div>
          <div class="card">
            <h3>1-Min Model Benchmark</h3>
            <div id="table-1m"></div>
          </div>
        </div>
      </div>
    </div>

    <!-- DAY-AHEAD TAB -->
    <div id="tabda" class="tab-pane">
      <div class="split-layout">
        <div class="card">
          <h3>Day-Ahead Forecast Inputs (Weather + Time Only)</h3>
          <div class="preset-row">
            <button class="preset-btn" onclick="applyDaPreset('clear_morn')">Clear Morning</button>
            <button class="preset-btn" onclick="applyDaPreset('clear_eve')">Clear Evening</button>
            <button class="preset-btn" onclick="applyDaPreset('overcast_eve')">Overcast Evening</button>
          </div>
          <div class="controls" id="ctrl-da"></div>
          <p class="note">No LDR or servo inputs required. Power is scaled from static lab cell (mW) to commercial PV Watts (default 1 mW = 5.0 W, ~330 W peak).</p>
        </div>
        <div>
          <div class="pred-banner" id="pred-da-banner"></div>
          <div class="grid-2">
            <div class="card">
              <h3>Day-Ahead Forecast Curve (Morning & Evening)</h3>
              <div id="chart-da-sweep" class="chart-box"></div>
            </div>
            <div class="card">
              <h3>Out-of-Fold Actual vs. Predicted (Static Panel)</h3>
              <div id="chart-da-oof" class="chart-box"></div>
            </div>
          </div>
          <div class="card">
            <h3>Day-Ahead Static Panel Benchmark</h3>
            <div id="table-da"></div>
          </div>
        </div>
      </div>
    </div>

    <!-- DATE EXPLORER TAB -->
    <div id="tabdates" class="tab-pane">
      <div class="card">
        <div style="display:flex; align-items:center; gap:14px; flex-wrap:wrap;">
          <h3 style="margin:0;">Inspect Experimental Date (Actual vs. Model Fit)</h3>
          <select id="date-select" style="max-width:220px;" onchange="loadDateProfile()"></select>
        </div>
      </div>
      <div class="grid-2">
        <div class="card">
          <h3>5-Minute Interval Profile (mW)</h3>
          <div id="chart-date-5m" class="chart-box"></div>
        </div>
        <div class="card">
          <h3>1-Minute Interval Profile (mW)</h3>
          <div id="chart-date-1m" class="chart-box"></div>
        </div>
      </div>
    </div>
  </div>

  <script>
    let SUMMARY = null;
    const layoutBase = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { color: "#e2e8f0", size: 12 },
      margin: { t: 25, r: 20, b: 45, l: 55 },
      xaxis: { gridcolor: "#1e293b" },
      yaxis: { gridcolor: "#1e293b" },
      legend: { orientation: "h", y: -0.22 }
    };

    function switchTab(id, btn) {
      document.querySelectorAll(".tab-pane").forEach(p => p.classList.remove("active"));
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      document.getElementById(id).classList.add("active");
      btn.classList.add("active");
      setTimeout(() => window.dispatchEvent(new Event("resize")), 40);
    }

    function fmtTime(mins) {
      const h = Math.floor(mins / 60);
      const m = mins % 60;
      return String(h).padStart(2, "0") + ":" + String(m).padStart(2, "0");
    }

    function renderTable(elId, rows, cols) {
      let html = "<table><thead><tr>" + cols.map(c => `<th>${c.label}</th>`).join("") + "</tr></thead><tbody>";
      rows.forEach(r => {
        html += "<tr>" + cols.map(c => {
          const val = r[c.key];
          return `<td>${c.fmt ? c.fmt(val) : val}</td>`;
        }).join("") + "</tr>";
      });
      html += "</tbody></table>";
      document.getElementById(elId).innerHTML = html;
    }

    function buildSensorControls(prefix) {
      const fields = [
        { key: "minute_of_day", label: "Time of Day", type: "range", min: 480, max: 1075, step: 5, val: 570, full: true, isTime: true },
        { key: "month", label: "Month", type: "select", opts: [[10, "October (10)"], [11, "November (11)"]], val: 10 },
        { key: "servo_angle_deg", label: "Servo Angle (°)", type: "number", min: 0, max: 180, step: 5, val: 15 },
        { key: "ldr1_adc", label: "LDR 1 (ADC)", type: "number", min: 0, max: 1023, step: 10, val: 730 },
        { key: "ldr2_adc", label: "LDR 2 (ADC)", type: "number", min: 0, max: 1023, step: 10, val: 680 },
        { key: "ldr_fixed_adc", label: "LDR Fixed (ADC)", type: "number", min: 0, max: 1023, step: 10, val: 520 },
        { key: "temp_C", label: "Temp (°C)", type: "number", min: 15, max: 45, step: 0.5, val: 31.5 },
        { key: "humidity_percent", label: "Humidity (%)", type: "number", min: 5, max: 100, step: 1, val: 28 },
        { key: "pressure_hPa", label: "Pressure (hPa)", type: "number", min: 990, max: 1030, step: 1, val: 1011 },
        { key: "cloud_cover_percent", label: "Cloud Cover (%)", type: "number", min: 0, max: 100, step: 5, val: 20 },
        { key: "wind_speed_m_s", label: "Wind Speed (m/s)", type: "number", min: 0, max: 15, step: 0.2, val: 2.2 },
      ];
      renderForm(`ctrl-${prefix}`, prefix, fields, () => runPredict(prefix));
    }

    function buildDaControls() {
      const fields = [
        { key: "minute_of_day", label: "Time of Day", type: "range", min: 480, max: 1075, step: 5, val: 945, full: true, isTime: true },
        { key: "month", label: "Month", type: "select", opts: [[10, "October (10)"], [11, "November (11)"]], val: 11 },
        { key: "scale_w_per_mw", label: "Scale (W per mW)", type: "number", min: 0.5, max: 50, step: 0.5, val: 5.0 },
        { key: "temp_C", label: "Temp (°C)", type: "number", min: 15, max: 45, step: 0.5, val: 33.5 },
        { key: "humidity_percent", label: "Humidity (%)", type: "number", min: 5, max: 100, step: 1, val: 24 },
        { key: "pressure_hPa", label: "Pressure (hPa)", type: "number", min: 990, max: 1030, step: 1, val: 1012 },
        { key: "cloud_cover_percent", label: "Cloud Cover (%)", type: "number", min: 0, max: 100, step: 5, val: 10 },
        { key: "wind_speed_m_s", label: "Wind Speed (m/s)", type: "number", min: 0, max: 15, step: 0.2, val: 2.0 },
      ];
      renderForm("ctrl-da", "da", fields, () => runPredict("da"));
    }

    function renderForm(containerId, prefix, fields, onChange) {
      const el = document.getElementById(containerId);
      el.innerHTML = fields.map(f => {
        const cls = f.full ? "field ctrl-full" : "field";
        if (f.type === "select") {
          const opts = f.opts.map(([v, txt]) => `<option value="${v}" ${v == f.val ? "selected" : ""}>${txt}</option>`).join("");
          return `<label class="${cls}"><span>${f.label}</span><select id="${prefix}_${f.key}">${opts}</select></label>`;
        }
        if (f.type === "range") {
          return `<label class="${cls}"><span>${f.label}: <strong id="${prefix}_${f.key}_lbl">${fmtTime(f.val)}</strong></span>` +
                 `<input type="range" id="${prefix}_${f.key}" min="${f.min}" max="${f.max}" step="${f.step}" value="${f.val}" /></label>`;
        }
        return `<label class="${cls}"><span>${f.label}</span><input type="number" id="${prefix}_${f.key}" min="${f.min}" max="${f.max}" step="${f.step}" value="${f.val}" /></label>`;
      }).join("");
      fields.forEach(f => {
        const inp = document.getElementById(`${prefix}_${f.key}`);
        inp.addEventListener("input", () => {
          if (f.isTime) document.getElementById(`${prefix}_${f.key}_lbl`).textContent = fmtTime(Number(inp.value));
          onChange();
        });
      });
    }

    function setFormValues(prefix, values) {
      Object.entries(values).forEach(([k, v]) => {
        const inp = document.getElementById(`${prefix}_${k}`);
        if (!inp) return;
        inp.value = v;
        const lbl = document.getElementById(`${prefix}_${k}_lbl`);
        if (lbl) lbl.textContent = fmtTime(Number(v));
      });
    }

    function applySensorPreset(prefix, name) {
      const presets = {
        sunny_morn: { minute_of_day: 570, month: 11, servo_angle_deg: 5, ldr1_adc: 750, ldr2_adc: 700, ldr_fixed_adc: 525, temp_C: 28.5, humidity_percent: 32, pressure_hPa: 1015, cloud_cover_percent: 0, wind_speed_m_s: 1.8 },
        bright_eve: { minute_of_day: 960, month: 10, servo_angle_deg: 5, ldr1_adc: 740, ldr2_adc: 650, ldr_fixed_adc: 530, temp_C: 32.2, humidity_percent: 28, pressure_hPa: 1009, cloud_cover_percent: 40, wind_speed_m_s: 2.5 },
        cloudy_eve: { minute_of_day: 1025, month: 11, servo_angle_deg: 0, ldr1_adc: 340, ldr2_adc: 300, ldr_fixed_adc: 270, temp_C: 33.0, humidity_percent: 35, pressure_hPa: 1011, cloud_cover_percent: 80, wind_speed_m_s: 3.2 },
      };
      setFormValues(prefix, presets[name]);
      runPredict(prefix);
    }

    function applyDaPreset(name) {
      const presets = {
        clear_morn: { minute_of_day: 570, month: 11, temp_C: 28.4, humidity_percent: 31, pressure_hPa: 1015, cloud_cover_percent: 0, wind_speed_m_s: 1.9 },
        clear_eve: { minute_of_day: 915, month: 11, temp_C: 33.8, humidity_percent: 19, pressure_hPa: 1012, cloud_cover_percent: 0, wind_speed_m_s: 2.1 },
        overcast_eve: { minute_of_day: 975, month: 10, temp_C: 32.1, humidity_percent: 29, pressure_hPa: 1008, cloud_cover_percent: 90, wind_speed_m_s: 3.4 },
      };
      setFormValues("da", presets[name]);
      runPredict("da");
    }

    function collectSensorPayload(prefix, mode) {
      const keys = ["minute_of_day", "month", "servo_angle_deg", "ldr1_adc", "ldr2_adc", "ldr_fixed_adc", "temp_C", "humidity_percent", "pressure_hPa", "cloud_cover_percent", "wind_speed_m_s"];
      const payload = { mode };
      keys.forEach(k => payload[k] = Number(document.getElementById(`${prefix}_${k}`).value));
      return payload;
    }

    function collectDaPayload() {
      const keys = ["minute_of_day", "month", "scale_w_per_mw", "temp_C", "humidity_percent", "pressure_hPa", "cloud_cover_percent", "wind_speed_m_s"];
      const payload = { mode: "dayahead" };
      keys.forEach(k => payload[k] = Number(document.getElementById(`da_${k}`).value));
      return payload;
    }

    async function runPredict(kind) {
      const payload = kind === "5m" ? collectSensorPayload("5m", "5min")
                    : kind === "1m" ? collectSensorPayload("1m", "1min")
                    : collectDaPayload();
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const out = await res.json();

      if (kind === "5m" || kind === "1m") {
        const gainText = out.gain_pct === null ? "N/A" : `${out.gain_pct >= 0 ? "+" : ""}${out.gain_pct.toFixed(1)}%`;
        document.getElementById(`pred-${kind}-banner`).innerHTML = `
          <div class="pred-box"><div class="ptitle">Tracking Panel</div><div class="pval" style="color:var(--blue)">${out.tracked_mW.toFixed(2)} mW</div></div>
          <div class="pred-box"><div class="ptitle">Fixed Panel</div><div class="pval" style="color:var(--green)">${out.fixed_mW.toFixed(2)} mW</div></div>
          <div class="pred-box"><div class="ptitle">Tracking Gain</div><div class="pval" style="color:var(--amber)">${gainText}</div></div>
          <div class="pred-box"><div class="ptitle">Solar Elevation (${out.session})</div><div class="pval" style="color:var(--purple)">${out.solar_elev_deg.toFixed(1)}°</div></div>
        `;
        Plotly.newPlot(`chart-${kind}-sweep`, [
          { x: out.sweep_times, y: out.sweep_tracked, name: "Tracking (mW)", type: "scatter", mode: "lines+markers", line: { color: "#38bdf8", width: 2.5 } },
          { x: out.sweep_times, y: out.sweep_fixed, name: "Fixed (mW)", type: "scatter", mode: "lines+markers", line: { color: "#34d399", width: 2.5 } },
        ], { ...layoutBase, xaxis: { ...layoutBase.xaxis, title: "Time of Day" }, yaxis: { ...layoutBase.yaxis, title: "Predicted Power (mW)" } }, { responsive: true });
      } else {
        document.getElementById("pred-da-banner").innerHTML = `
          <div class="pred-box"><div class="ptitle">Forecasted Power (Scaled)</div><div class="pval" style="color:var(--amber)">${out.power_W.toFixed(2)} W</div></div>
          <div class="pred-box"><div class="ptitle">Equivalent Lab Cell</div><div class="pval" style="color:var(--blue)">${out.raw_mW.toFixed(2)} mW</div></div>
          <div class="pred-box"><div class="ptitle">Solar Elevation (${out.session})</div><div class="pval" style="color:var(--purple)">${out.solar_elev_deg.toFixed(1)}°</div></div>
          <div class="pred-box"><div class="ptitle">Scale Multiplier</div><div class="pval" style="color:var(--green)">${out.scale_w_per_mw.toFixed(1)} W/mW</div></div>
        `;
        Plotly.newPlot("chart-da-sweep", [
          { x: out.sweep_times, y: out.sweep_power_W, name: "Day-Ahead Static PV (W)", type: "scatter", mode: "lines+markers", line: { color: "#fbbf24", width: 2.5 }, fill: "tozeroy", fillcolor: "rgba(251,191,36,0.12)" },
        ], { ...layoutBase, xaxis: { ...layoutBase.xaxis, title: "Time of Day" }, yaxis: { ...layoutBase.yaxis, title: "Predicted Power (W)" } }, { responsive: true });
      }
    }

    async function loadDateProfile() {
      const dateStr = document.getElementById("date-select").value;
      const res = await fetch(`/api/day_profile?date=${encodeURIComponent(dateStr)}`);
      const data = await res.json();
      [
        ["chart-date-5m", data.data_5m],
        ["chart-date-1m", data.data_1m],
      ].forEach(([elId, d]) => {
        Plotly.newPlot(elId, [
          { x: d.times, y: d.actual_tracked, name: "Actual Tracking", mode: "markers", marker: { color: "#38bdf8", size: 7 } },
          { x: d.times, y: d.pred_tracked, name: "Pred Tracking", mode: "lines", line: { color: "#38bdf8", dash: "dot", width: 2 } },
          { x: d.times, y: d.actual_fixed, name: "Actual Fixed", mode: "markers", marker: { color: "#34d399", size: 7 } },
          { x: d.times, y: d.pred_fixed, name: "Pred Fixed", mode: "lines", line: { color: "#34d399", dash: "dot", width: 2 } },
        ], { ...layoutBase, xaxis: { ...layoutBase.xaxis, title: "Time" }, yaxis: { ...layoutBase.yaxis, title: "Power (mW)" } }, { responsive: true });
      });
    }

    async function init() {
      const res = await fetch("/api/summary");
      SUMMARY = await res.json();

      document.getElementById("overview-kpis").innerHTML = `
        <div class="kpi"><div class="label">5-Min Best Model</div><div class="val" style="color:var(--blue)">R² ${SUMMARY.info_5m.cv_r2.toFixed(4)}</div><div class="sub">${SUMMARY.info_5m.best_model} | MAE ${SUMMARY.info_5m.cv_mae.toFixed(2)} mW | n=${SUMMARY.info_5m.training_samples}</div></div>
        <div class="kpi"><div class="label">1-Min Best Model</div><div class="val" style="color:var(--purple)">R² ${SUMMARY.info_1m.cv_r2.toFixed(4)}</div><div class="sub">${SUMMARY.info_1m.best_model} | MAE ${SUMMARY.info_1m.cv_mae.toFixed(2)} mW | n=${SUMMARY.info_1m.training_samples}</div></div>
        <div class="kpi"><div class="label">Day-Ahead Static (Weather+Time)</div><div class="val" style="color:var(--amber)">R² ${SUMMARY.info_da.cv_r2.toFixed(4)}</div><div class="sub">${SUMMARY.info_da.best_model} | MAE ${SUMMARY.info_da.cv_mae_W.toFixed(2)} W | n=${SUMMARY.info_da.training_samples}</div></div>
        <div class="kpi"><div class="label">Power Scaling (Day-Ahead)</div><div class="val" style="color:var(--green)">1 mW → ${SUMMARY.info_da.mw_to_scaled_watts.toFixed(1)} W</div><div class="sub">x${SUMMARY.info_da.panel_capacity_multiplier} commercial PV module (~331 W peak)</div></div>
      `;

      const resRows = SUMMARY.cmp_res;
      Plotly.newPlot("chart-ov-r2", [
        { x: resRows.map(r => r.Model), y: resRows.map(r => r.R2_5min), name: "5-Min (n=252)", type: "bar", marker: { color: "#38bdf8" } },
        { x: resRows.map(r => r.Model), y: resRows.map(r => r.R2_1min), name: "1-Min (n=1107)", type: "bar", marker: { color: "#a78bfa" } },
      ], { ...layoutBase, barmode: "group", yaxis: { ...layoutBase.yaxis, title: "R² Score" } }, { responsive: true });

      Plotly.newPlot("chart-ov-mae", [
        { x: resRows.map(r => r.Model), y: resRows.map(r => r.MAE_5min), name: "5-Min (n=252)", type: "bar", marker: { color: "#34d399" } },
        { x: resRows.map(r => r.Model), y: resRows.map(r => r.MAE_1min), name: "1-Min (n=1107)", type: "bar", marker: { color: "#fbbf24" } },
      ], { ...layoutBase, barmode: "group", yaxis: { ...layoutBase.yaxis, title: "MAE (mW)" } }, { responsive: true });

      renderTable("table-res", resRows, [
        { key: "Model", label: "Model" },
        { key: "MAE_5min", label: "MAE 5m (mW)", fmt: v => v.toFixed(3) },
        { key: "RMSE_5min", label: "RMSE 5m (mW)", fmt: v => v.toFixed(3) },
        { key: "R2_5min", label: "R² 5m", fmt: v => v.toFixed(4) },
        { key: "MAE_1min", label: "MAE 1m (mW)", fmt: v => v.toFixed(3) },
        { key: "RMSE_1min", label: "RMSE 1m (mW)", fmt: v => v.toFixed(3) },
        { key: "R2_1min", label: "R² 1m", fmt: v => v.toFixed(4) },
      ]);

      renderTable("table-5m", SUMMARY.cmp_5m, [
        { key: "Model", label: "Model" },
        { key: "MAE", label: "MAE (mW)", fmt: v => v.toFixed(4) },
        { key: "RMSE", label: "RMSE (mW)", fmt: v => v.toFixed(4) },
        { key: "R2", label: "R²", fmt: v => v.toFixed(4) },
      ]);

      renderTable("table-1m", SUMMARY.cmp_1m, [
        { key: "Model", label: "Model" },
        { key: "MAE", label: "MAE (mW)", fmt: v => v.toFixed(4) },
        { key: "RMSE", label: "RMSE (mW)", fmt: v => v.toFixed(4) },
        { key: "R2", label: "R²", fmt: v => v.toFixed(4) },
      ]);

      renderTable("table-da", SUMMARY.cmp_da, [
        { key: "Model", label: "Model" },
        { key: "MAE_W", label: "MAE (W)", fmt: v => v.toFixed(2) },
        { key: "RMSE_W", label: "RMSE (W)", fmt: v => v.toFixed(2) },
        { key: "MAE_raw_mW", label: "Raw MAE (mW)", fmt: v => v.toFixed(2) },
        { key: "R2", label: "R²", fmt: v => v.toFixed(4) },
      ]);

      const oof = SUMMARY.oof_da;
      const maxVal = Math.max(...oof.map(r => Math.max(r.power_W, r.predicted_power_W))) * 1.05;
      Plotly.newPlot("chart-da-oof", [
        { x: oof.map(r => r.power_W), y: oof.map(r => r.predicted_power_W), text: oof.map(r => `${r.date} ${r.session}`), mode: "markers", name: "5-Min Bins", marker: { color: "#a78bfa", size: 8, opacity: 0.78 } },
        { x: [0, maxVal], y: [0, maxVal], mode: "lines", name: "Ideal (y=x)", line: { color: "#94a3b8", dash: "dash" } },
      ], { ...layoutBase, xaxis: { ...layoutBase.xaxis, title: "Actual Scaled Power (W)" }, yaxis: { ...layoutBase.yaxis, title: "Predicted Scaled Power (W)" } }, { responsive: true });

      const sel = document.getElementById("date-select");
      SUMMARY.dates.forEach(d => {
        const opt = document.createElement("option");
        opt.value = d;
        opt.textContent = d;
        sel.appendChild(opt);
      });
      sel.value = SUMMARY.dates.includes("2026-10-16") ? "2026-10-16" : SUMMARY.dates[0];

      buildSensorControls("5m");
      buildSensorControls("1m");
      buildDaControls();
      await Promise.all([runPredict("5m"), runPredict("1m"), runPredict("da"), loadDateProfile()]);
    }

    init();
  </script>
</body>
</html>
"""


def make_handler(state: SolarAppState):
    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_json(self, obj: dict, status: int = HTTPStatus.OK):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/plotly.min.js":
                with open(PLOTLY_JS_PATH, "rb") as f:
                    body = f.read()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/api/summary":
                self._send_json(state.summary_payload())
            elif parsed.path == "/api/day_profile":
                qs = parse_qs(parsed.query)
                date_str = qs.get("date", [state.available_dates[0]])[0]
                self._send_json(state.date_profile(date_str))
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            if self.path == "/api/predict":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                self._send_json(state.predict(payload))
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

    return DashboardHandler


def find_free_port(preferred: int = DEFAULT_PORT) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    state = SolarAppState()
    port = find_free_port(DEFAULT_PORT)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(state))
    url = f"http://127.0.0.1:{port}"
    print("=" * 60)
    print("SOLAR ENERGY PREDICTION DASHBOARD RUNNING")
    print(f"Open in browser: {url}")
    print("Press Ctrl+C to stop.")
    print("=" * 60)
    if os.environ.get("NO_BROWSER") != "1":
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server...")
        server.server_close()


if __name__ == "__main__":
    main()
