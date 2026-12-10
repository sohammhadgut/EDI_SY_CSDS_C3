"""
05_alert_recommendation_engine.py

Implements the "Rule-Based Alert & Recommendation Engine" block from the
system diagram: compares the ML model's Predicted Generation Output against
actual metered generation and flags underperformance (possible soiling,
shading, or a fault) or unexpected overperformance (possible sensor/meter
issue worth checking).

WHY THIS ISN'T AS SIMPLE AS "IF ACTUAL < PREDICTED*0.8, ALERT":
An early version of this script did exactly that, at the hourly level, with
a hand-picked -20%/-35% threshold. Testing it against the real test set
showed it flagging ~31% of ALL hours as "severe underperformance" - almost
entirely model noise and a ~20-25% systematic over-prediction bias on the
unseen test period (H2 2023), not real faults. Three fixes were needed
before the alert engine was trustworthy:

  1. BIAS CORRECTION - a single multiplicative correction factor is learned
     on the validation set (never test) and applied to predictions before
     any comparison, removing systematic drift.
  2. DAILY AGGREGATION - hourly deviation is dominated by point-in-time
     forecast noise. Summing to daily totals per station averages a lot of
     that noise out and gives a far more stable signal.
  3. CALIBRATED THRESHOLDS - instead of round numbers picked by hand,
     thresholds are the 5th/25th/75th/95th percentiles of the (corrected,
     daily) deviation distribution measured on the validation set. This
     keeps the false-alarm rate on genuinely normal days at roughly the
     percentile chosen, by construction.
  4. PERSISTENCE RULE - a single bad day is flagged as "WATCH" (log it,
     no action). Only 2+ consecutive bad days for the same station become
     an "ACTIONABLE" alert - this mirrors how real O&M teams triage noisy
     sensor data, and further suppresses one-off false alarms.

Usage:
    python src/05_alert_recommendation_engine.py
"""

import json
import joblib
import numpy as np
import pandas as pd

from common import (
    DATA_DIR, MODEL_DIR, OUTPUT_DIR, TARGET, FEATURES,
    compute_bias_correction, daily_aggregate, calibrate_thresholds,
)

PERSISTENCE_DAYS = 2  # consecutive bad days required to escalate to ACTIONABLE


def classify(pct_dev: float, thresholds: dict) -> tuple[str, str]:
    if pct_dev <= thresholds["severe_underperform_pct"]:
        return ("SEVERE_UNDERPERFORMANCE",
                "Output far below forecast for the day. Inspect for panel "
                "soiling, shading, or a possible inverter/wiring fault.")
    if pct_dev <= thresholds["mild_underperform_pct"]:
        return ("MILD_UNDERPERFORMANCE",
                "Output modestly below forecast. Note for the next "
                "scheduled inspection round.")
    if pct_dev >= thresholds["overperform_pct"]:
        return ("UNEXPECTED_OVERPERFORMANCE",
                "Output notably above forecast. Usually clearer skies than "
                "the weather feed captured - check meter calibration if "
                "this recurs often.")
    return ("NORMAL", "Within expected day-to-day variation - no action needed.")


def add_persistence_flag(daily_alerts: pd.DataFrame) -> pd.DataFrame:
    """
    Escalate a station's alert to ACTIONABLE only once it has shown a
    non-NORMAL severity for PERSISTENCE_DAYS consecutive days. Isolated
    single-day flags are kept as WATCH (visible, but not urgent) since at
    this model's accuracy a single day's deviation is still often noise.
    """
    daily_alerts = daily_alerts.sort_values(["station_id", "date"]).copy()
    daily_alerts["is_flagged"] = daily_alerts["severity"] != "NORMAL"

    priorities = []
    for station, grp in daily_alerts.groupby("station_id"):
        flagged = grp["is_flagged"].values
        run = 0
        station_priority = []
        for f in flagged:
            run = run + 1 if f else 0
            station_priority.append(
                "ACTIONABLE" if run >= PERSISTENCE_DAYS
                else ("WATCH" if f else "NONE")
            )
        priorities.extend(station_priority)
    daily_alerts["priority"] = priorities
    return daily_alerts


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading val/test sets + trained XGBoost model...")
    val = pd.read_csv(DATA_DIR / "val.csv", parse_dates=["Time"])
    test = pd.read_csv(DATA_DIR / "test.csv", parse_dates=["Time"])
    model = joblib.load(MODEL_DIR / "xgboost.joblib")

    # --- Step 1: calibrate bias correction + thresholds on VALIDATION ---
    pred_val = model.predict(val[FEATURES])
    correction = compute_bias_correction(val[TARGET].values, pred_val)
    val = val.assign(pred=pred_val * correction)
    daily_val = daily_aggregate(val, TARGET, "pred")
    daily_val = daily_val[daily_val["pred"] > 5]  # skip near-zero days
    daily_val["pct_dev"] = (daily_val[TARGET] - daily_val["pred"]) / daily_val["pred"] * 100
    thresholds = calibrate_thresholds(daily_val)

    print(f"\nBias correction factor (learned on validation): {correction:.4f}")
    print(f"Calibrated thresholds (from validation daily deviation): {thresholds}")

    with open(OUTPUT_DIR / "alert_calibration.json", "w") as f:
        json.dump({"bias_correction": correction, "thresholds": thresholds}, f, indent=2)

    # --- Step 2: apply to TEST set (unseen), daily aggregation ---
    pred_test = model.predict(test[FEATURES]) * correction
    test = test.assign(pred=pred_test)
    daily_test = daily_aggregate(test, TARGET, "pred")
    daily_test = daily_test[daily_test["pred"] > 5]
    daily_test["pct_dev"] = (daily_test[TARGET] - daily_test["pred"]) / daily_test["pred"] * 100

    severities, recs = zip(*daily_test["pct_dev"].map(lambda p: classify(p, thresholds)))
    daily_test["severity"] = severities
    daily_test["recommendation"] = recs

    # --- Step 3: persistence rule ---
    daily_test = add_persistence_flag(daily_test)

    daily_test.to_csv(OUTPUT_DIR / "alerts_daily.csv", index=False)

    summary = (
        daily_test.groupby(["severity", "priority"])
        .size().rename("count").reset_index()
        .sort_values("count", ascending=False)
    )
    summary.to_csv(OUTPUT_DIR / "alerts_summary.csv", index=False)

    print(f"\nEvaluated {len(daily_test):,} station-days on the test set "
          f"({test['Time'].min()} -> {test['Time'].max()})")
    print("\nSeverity x priority breakdown:")
    print(summary.to_string(index=False))

    actionable = daily_test[daily_test["priority"] == "ACTIONABLE"]
    n_stations_actionable = actionable["station_id"].nunique()
    print(f"\n{len(actionable)} ACTIONABLE station-days across "
          f"{n_stations_actionable} station(s) - i.e. 2+ consecutive "
          f"underperforming/overperforming days, the cases actually worth "
          f"sending someone to check.")

    print(f"\nSaved: {OUTPUT_DIR}/alerts_daily.csv, "
          f"{OUTPUT_DIR}/alerts_summary.csv, "
          f"{OUTPUT_DIR}/alert_calibration.json")


if __name__ == "__main__":
    main()
