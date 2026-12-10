"""
04_compare_and_feature_importance.py

  1. Fits the trivial baseline (linear regression on irradiance alone) so
     we can prove the ML models are earning their complexity.
  2. Loads the already-trained Random Forest + XGBoost models.
  3. Builds one final comparison table (outputs/metrics_summary.csv).
  4. Extracts feature importance from both models to sanity-check that
     irradiance dominates, as physics predicts.

Usage:
    python src/04_compare_and_feature_importance.py
"""

import json
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression

from common import MODEL_DIR, OUTPUT_DIR, TARGET, FEATURES
from common import load_split, evaluate


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train, val = load_split()
    X_train, y_train = train[FEATURES], train[TARGET]
    X_val, y_val = val[FEATURES], val[TARGET]

    results = []

    print("=== Baseline: Linear Regression (irradiance only) ===")
    baseline = LinearRegression()
    baseline.fit(X_train[["irradiance_wm2"]], y_train)
    pred_base = baseline.predict(X_val[["irradiance_wm2"]])
    results.append(evaluate(y_val.values, pred_base,
                             "Baseline (linear, irradiance-only)"))

    rf = joblib.load(MODEL_DIR / "random_forest.joblib")
    xgb = joblib.load(MODEL_DIR / "xgboost.joblib")

    print("\n=== Random Forest (reloaded) ===")
    pred_rf = rf.predict(X_val)
    results.append(evaluate(y_val.values, pred_rf, "Random Forest"))

    print("\n=== XGBoost (reloaded) ===")
    pred_xgb = xgb.predict(X_val)
    results.append(evaluate(y_val.values, pred_xgb, "XGBoost"))

    metrics_df = pd.DataFrame(results)
    metrics_df.to_csv(OUTPUT_DIR / "metrics_summary.csv", index=False)
    print(f"\n=== Final comparison (saved to {OUTPUT_DIR}/metrics_summary.csv) ===")
    print(metrics_df.to_string(index=False))

    importance = pd.DataFrame({
        "feature": FEATURES,
        "xgboost_importance": xgb.feature_importances_,
        "random_forest_importance": rf.feature_importances_,
    }).sort_values("xgboost_importance", ascending=False)
    importance.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    print("\n=== Feature importance (top 8, sorted by XGBoost) ===")
    print(importance.head(8).to_string(index=False))

    with open(OUTPUT_DIR / "feature_list.json", "w") as f:
        json.dump(FEATURES, f, indent=2)


if __name__ == "__main__":
    main()
