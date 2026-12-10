"""
common.py

Shared paths, constants, and helper functions used by every stage of the
pipeline (01 through 04). Paths are resolved relative to the project root
(the folder containing this `src/` directory), so the scripts work no
matter what directory you run `python` from.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

# ---------------------------------------------------------------------------
# Paths (all relative to the project root, i.e. one level above this file)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ml_ready_dataset.csv"
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

TARGET = "generation(kWh)"

WEATHER_COLS = [
    "irradiance_wm2", "rainfall_mm", "rh_pct", "slp_hpa",
    "temp_c", "visibility_km", "wind_speed_ms", "wind_dir_deg",
]

FEATURES = [
    "irradiance_wm2", "rainfall_mm", "rh_pct", "slp_hpa", "temp_c",
    "visibility_km", "wind_speed_ms", "wind_dir_deg",
    "hour_of_day", "day_of_year", "month",
    "sin_hour", "cos_hour", "sin_day", "cos_day",
    "station_capacity_kwh",
]

# Chronological split boundaries - NOT a random split. Hourly PV readings
# are highly autocorrelated, so shuffling before splitting would leak
# future information into training and make metrics look artificially good.
TRAIN_END = "2022-12-31 23:59:59"
VAL_END = "2023-06-30 23:59:59"
# anything after VAL_END goes to test

# ---------------------------------------------------------------------------
# Hardware validation (fixed vs. tracked panel prototype)
# ---------------------------------------------------------------------------
# Expected schema for your Arduino/LDR/servo prototype log, in "long" format
# so a single CSV can hold both panels:
#   Time (timestamp), panel_type ("fixed" or "tracked"),
#   voltage_V, current_A, angle_deg
# Place it at data/raw/hardware_log.csv. If it's missing, too short, or
# clearly implausible, 06_hardware_validation.py falls back to a clearly
# labeled synthetic demo so the dashboard still runs end-to-end.
HARDWARE_LOG_PATH = PROJECT_ROOT / "data" / "raw" / "hardware_log.csv"
MIN_HARDWARE_ROWS = 20  # below this, treat the log as too sparse to trust


# ---------------------------------------------------------------------------
# Alert engine calibration helpers
# ---------------------------------------------------------------------------
def compute_bias_correction(actual: np.ndarray, pred: np.ndarray) -> float:
    """
    Global multiplicative correction factor, learned on the VALIDATION set
    only (never on test), that removes systematic over/under-prediction
    bias before any percentage-deviation alerting is done. Point-in-time
    tree model forecasts are rarely perfectly calibrated on unseen periods
    (e.g. seasonal drift) - correcting the mean bias first prevents that
    drift from being misread as a stream of "hardware faults".
    """
    return float(np.sum(actual) / np.sum(pred))


def daily_aggregate(df: pd.DataFrame, actual_col: str, pred_col: str) -> pd.DataFrame:
    """Sum hourly generation to daily totals per station. Averages out a
    lot of hourly model noise, giving a more stable signal for alerting
    than raw hourly percentage deviation."""
    d = df.copy()
    d["date"] = pd.to_datetime(d["Time"]).dt.date
    daily = d.groupby(["station_id", "date"])[[actual_col, pred_col]].sum().reset_index()
    return daily


def calibrate_thresholds(daily_val: pd.DataFrame, pct_col: str = "pct_dev") -> dict:
    """
    Derive alert thresholds from the empirical distribution of % deviation
    on the VALIDATION set (already bias-corrected), rather than picking
    round numbers by hand. Using the 5th/25th/75th/95th percentiles keeps
    the false-alarm rate on genuinely normal days close to ~10% each
    direction by construction, instead of an arbitrary guess.
    """
    q = daily_val[pct_col].quantile([0.05, 0.25, 0.75, 0.95])
    return {
        "severe_underperform_pct": float(q[0.05]),
        "mild_underperform_pct": float(q[0.25]),
        "overperform_pct": float(q[0.95]),
        "mild_overperform_pct": float(q[0.75]),
    }


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_split():
    """Load the train/val CSVs produced by 01_preprocess_and_split.py."""
    train = pd.read_csv(DATA_DIR / "train.csv", parse_dates=["Time"])
    val = pd.read_csv(DATA_DIR / "val.csv", parse_dates=["Time"])
    return train, val


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(y_true, y_pred, label):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    # MAPE computed only above a small threshold - otherwise dawn/dusk
    # near-zero generation hours make the metric explode and become useless.
    mask = y_true > 1.0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    print(f"[{label}] MAE={mae:.3f} kWh | RMSE={rmse:.3f} kWh | "
          f"R2={r2:.4f} | MAPE(>1kWh)={mape:.1f}%")
    return {"model": label, "MAE": mae, "RMSE": rmse, "R2": r2,
            "MAPE_above_1kWh_pct": mape}


def time_series_cv_score(model, X, y, n_splits=3):
    """Mean CV MAE using expanding-window time series folds (no shuffling)."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    maes = []
    for fold, (tr_idx, va_idx) in enumerate(tscv.split(X), start=1):
        model.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        pred = model.predict(X.iloc[va_idx])
        mae = mean_absolute_error(y.iloc[va_idx], pred)
        maes.append(mae)
        print(f"    fold {fold}: MAE={mae:.3f} kWh "
              f"(train={len(tr_idx):,}, val={len(va_idx):,})")
    return float(np.mean(maes))
