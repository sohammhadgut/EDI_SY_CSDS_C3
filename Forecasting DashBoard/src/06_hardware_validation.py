"""
06_hardware_validation.py

Implements the "Validation & Comparison (Fixed vs Tracked)" half of the
Validation & Comparison block, fed by your Arduino + LDR + servo hardware
prototype.

WHY THIS SCRIPT HAS A FALLBACK MODE:
You flagged that the hardware prototype isn't guaranteed to produce a good
dataset (sensor noise, limited logging duration, calibration issues, etc).
Rather than let that block the rest of the software module, this script:

  1. Looks for a real hardware log at data/raw/hardware_log.csv.
  2. Validates it: enough rows? both panel types present? plausible value
     ranges (0-30V, 0-5A is typical for a small prototype)?
  3. If the real log passes those checks, it's used, and the output is
     clearly labeled SOURCE = "real_hardware_log".
  4. If it's missing, too short, or fails the sanity checks, this script
     generates a clearly labeled SYNTHETIC DEMO dataset instead, based on
     typical published single-axis tracking gains (15-25% daily energy
     yield improvement over a fixed panel), so the dashboard and your
     report still have something to show. Every output row/file is
     labeled SOURCE = "synthetic_demo" so nobody can mistake it for real
     results.

This means your software module doesn't have a hard dependency on the
hardware prototype working - you can develop, demo, and even present the
dashboard before the hardware is finished, then swap in the real CSV the
moment it's ready with zero code changes.

Expected hardware_log.csv schema (long format, one row per reading):
    Time         - timestamp
    panel_type   - "fixed" or "tracked"
    voltage_V    - measured voltage
    current_A    - measured current
    angle_deg    - servo angle (tracked panel only; blank/0 for fixed)

Usage:
    python src/06_hardware_validation.py
"""

import numpy as np
import pandas as pd

from common import HARDWARE_LOG_PATH, MIN_HARDWARE_ROWS, OUTPUT_DIR

PLAUSIBLE_VOLTAGE_RANGE = (0, 30)     # volts, typical small PV prototype
PLAUSIBLE_CURRENT_RANGE = (0, 5)      # amps
SYNTHETIC_TRACKING_GAIN_PCT = 20.0    # literature-typical single-axis gain
RANDOM_SEED = 42


def try_load_real_log() -> pd.DataFrame | None:
    if not HARDWARE_LOG_PATH.exists():
        print(f"[hardware] No log found at {HARDWARE_LOG_PATH} -> will use synthetic demo data.")
        return None

    df = pd.read_csv(HARDWARE_LOG_PATH, parse_dates=["Time"])

    if len(df) < MIN_HARDWARE_ROWS:
        print(f"[hardware] Log has only {len(df)} rows (< {MIN_HARDWARE_ROWS}) "
              f"-> too sparse to trust, falling back to synthetic demo data.")
        return None

    panel_types = set(df["panel_type"].unique())
    if not {"fixed", "tracked"}.issubset(panel_types):
        print(f"[hardware] Log is missing one of the panel_type values "
              f"(found: {panel_types}) -> falling back to synthetic demo data.")
        return None

    v_ok = df["voltage_V"].between(*PLAUSIBLE_VOLTAGE_RANGE).mean()
    i_ok = df["current_A"].between(*PLAUSIBLE_CURRENT_RANGE).mean()
    if v_ok < 0.9 or i_ok < 0.9:
        print(f"[hardware] {1-v_ok:.0%} of voltage / {1-i_ok:.0%} of current "
              f"readings are outside a plausible range -> log looks unreliable, "
              f"falling back to synthetic demo data.")
        return None

    print(f"[hardware] Loaded {len(df):,} valid readings from real hardware log.")
    return df


def generate_synthetic_log(n_days: int = 14) -> pd.DataFrame:
    """
    Clearly-labeled synthetic demo data standing in for the hardware
    prototype. Built from a simple daylight irradiance-like curve (sine
    bump between ~6am-6pm) plus noise, with the tracked panel getting a
    fixed +SYNTHETIC_TRACKING_GAIN_PCT% boost (typical of single-axis
    tracking literature) plus its own independent noise - it is NOT derived
    from or fitted to any real measurement.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    timestamps = pd.date_range("2024-01-01 06:00", periods=n_days * 13, freq="h")
    timestamps = timestamps[timestamps.hour.isin(range(6, 19))]

    hour_frac = (timestamps.hour + timestamps.minute / 60 - 6) / 12
    base_irradiance = np.clip(np.sin(hour_frac * np.pi), 0, None)

    rows = []
    for ts, irr in zip(timestamps, base_irradiance):
        # Voltage stays roughly constant with irradiance (realistic PV
        # behavior below the panel's open-circuit limit); current scales
        # with irradiance. This keeps power roughly *linear* in irradiance,
        # so the tracking gain applied to current also shows up as ~that
        # same % gain in power - matching how the number is described.
        fixed_v = 12 + rng.normal(0, 0.3)
        fixed_i = max(1.5 * irr + rng.normal(0, 0.05), 0)
        rows.append({"Time": ts, "panel_type": "fixed",
                     "voltage_V": max(fixed_v, 0), "current_A": fixed_i,
                     "angle_deg": 0.0})

        gain = 1 + SYNTHETIC_TRACKING_GAIN_PCT / 100
        tracked_v = 12 + rng.normal(0, 0.3)
        tracked_i = max(1.5 * irr * gain + rng.normal(0, 0.05), 0)
        idx = list(timestamps).index(ts)
        angle = float(np.clip((hour_frac[idx] - 0.5) * 120, -60, 60))
        rows.append({"Time": ts, "panel_type": "tracked",
                     "voltage_V": max(tracked_v, 0), "current_A": tracked_i,
                     "angle_deg": angle})

    df = pd.DataFrame(rows)
    print(f"[hardware] Generated {len(df):,} SYNTHETIC DEMO readings "
          f"({n_days} days, fixed vs tracked, ~{SYNTHETIC_TRACKING_GAIN_PCT:.0f}% "
          f"assumed tracking gain). Replace data/raw/hardware_log.csv with real "
          f"logs as soon as they're available.")
    return df


def compute_comparison(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["power_W"] = df["voltage_V"] * df["current_A"]
    df["date"] = pd.to_datetime(df["Time"]).dt.date

    daily = (
        df.groupby(["date", "panel_type"])["power_W"]
        .mean()  # mean power proxy; multiply by hours logged for energy if needed
        .unstack("panel_type")
        .rename(columns={"fixed": "fixed_mean_power_W", "tracked": "tracked_mean_power_W"})
        .reset_index()
    )
    daily["tracking_gain_pct"] = (
        (daily["tracked_mean_power_W"] - daily["fixed_mean_power_W"])
        / daily["fixed_mean_power_W"].replace(0, np.nan) * 100
    )
    return daily


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    real = try_load_real_log()
    if real is not None:
        source = "real_hardware_log"
        df = real
    else:
        source = "synthetic_demo"
        df = generate_synthetic_log()

    daily = compute_comparison(df)
    daily["source"] = source
    daily.to_csv(OUTPUT_DIR / "hardware_fixed_vs_tracked.csv", index=False)

    mean_gain = daily["tracking_gain_pct"].mean()
    print(f"\nSOURCE: {source}")
    print(f"Mean daily tracking gain: {mean_gain:.1f}%")
    print(f"Saved: {OUTPUT_DIR}/hardware_fixed_vs_tracked.csv "
          f"(source column marks whether this is real or synthetic-demo data)")


if __name__ == "__main__":
    main()
