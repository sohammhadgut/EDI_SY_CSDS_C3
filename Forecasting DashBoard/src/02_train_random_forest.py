"""
02_train_random_forest.py

Trains a Random Forest regressor to predict hourly generation(kWh).
  1. Runs 3-fold TimeSeriesSplit CV on the training set (lighter forest,
     just to sanity-check stability across time before committing).
  2. Fits the final, fuller forest on all of the training data.
  3. Evaluates on the held-out validation set.
  4. Saves the model to models/random_forest.joblib and predictions to
     outputs/val_predictions_rf.csv.

Note on runtime: Random Forest training time scales with n_estimators x
depth x rows x cores. n_estimators=100 takes ~2 minutes on a single CPU
core; a normal multi-core laptop will be much faster, and you can raise
n_estimators for a small accuracy bump if you have the cores to spare.

Usage:
    python src/02_train_random_forest.py
"""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from common import MODEL_DIR, OUTPUT_DIR, TARGET, FEATURES
from common import load_split, evaluate, time_series_cv_score


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train, val = load_split()
    X_train, y_train = train[FEATURES], train[TARGET]
    X_val, y_val = val[FEATURES], val[TARGET]

    print("=== Random Forest: 3-fold time-series CV (lighter forest) ===")
    cv_model = RandomForestRegressor(
        n_estimators=40, max_depth=11, min_samples_leaf=5,
        n_jobs=-1, random_state=42,
    )
    cv_mae = time_series_cv_score(cv_model, X_train, y_train, n_splits=3)
    print(f"  mean CV MAE: {cv_mae:.3f} kWh")

    print("\nFitting final Random Forest on full training set...")
    rf = RandomForestRegressor(
        n_estimators=100, max_depth=14, min_samples_leaf=3,
        n_jobs=-1, random_state=42,
    )
    rf.fit(X_train, y_train)

    pred_val = rf.predict(X_val)
    metrics = evaluate(y_val.values, pred_val, "Random Forest")

    joblib.dump(rf, MODEL_DIR / "random_forest.joblib")
    pd.DataFrame({
        "Time": val["Time"], "station_id": val["station_id"],
        "y_true": y_val.values, "y_pred_rf": pred_val,
    }).to_csv(OUTPUT_DIR / "val_predictions_rf.csv", index=False)

    pd.DataFrame([metrics]).to_csv(OUTPUT_DIR / "metrics_rf.csv", index=False)
    print(f"\nSaved model to {MODEL_DIR}/random_forest.joblib")
    print(f"Saved predictions to {OUTPUT_DIR}/val_predictions_rf.csv")


if __name__ == "__main__":
    main()
