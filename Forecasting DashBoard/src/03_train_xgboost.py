"""
03_train_xgboost.py

Trains an XGBoost regressor to predict hourly generation(kWh). Same
methodology as the Random Forest script (TimeSeriesSplit CV, then a final
fit on all training data, evaluated on the held-out validation set).

XGBoost with tree_method='hist' is much faster than Random Forest, so we
can afford a bigger, better-tuned model within the same runtime budget.

Usage:
    python src/03_train_xgboost.py
"""

import joblib
import pandas as pd
from xgboost import XGBRegressor

from common import MODEL_DIR, OUTPUT_DIR, TARGET, FEATURES
from common import load_split, evaluate, time_series_cv_score


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train, val = load_split()
    X_train, y_train = train[FEATURES], train[TARGET]
    X_val, y_val = val[FEATURES], val[TARGET]

    print("=== XGBoost: 3-fold time-series CV ===")
    cv_model = XGBRegressor(
        n_estimators=200, max_depth=6, learning_rate=0.08,
        subsample=0.8, colsample_bytree=0.8,
        tree_method="hist", n_jobs=-1, random_state=42,
    )
    cv_mae = time_series_cv_score(cv_model, X_train, y_train, n_splits=3)
    print(f"  mean CV MAE: {cv_mae:.3f} kWh")

    print("\nFitting final XGBoost on full training set...")
    xgb = XGBRegressor(
        n_estimators=500, max_depth=7, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        tree_method="hist", n_jobs=-1, random_state=42,
    )
    xgb.fit(X_train, y_train)

    pred_val = xgb.predict(X_val)
    metrics = evaluate(y_val.values, pred_val, "XGBoost")

    joblib.dump(xgb, MODEL_DIR / "xgboost.joblib")
    pd.DataFrame({
        "Time": val["Time"], "station_id": val["station_id"],
        "y_true": y_val.values, "y_pred_xgb": pred_val,
    }).to_csv(OUTPUT_DIR / "val_predictions_xgb.csv", index=False)

    pd.DataFrame([metrics]).to_csv(OUTPUT_DIR / "metrics_xgb.csv", index=False)
    print(f"\nSaved model to {MODEL_DIR}/xgboost.joblib")
    print(f"Saved predictions to {OUTPUT_DIR}/val_predictions_xgb.csv")


if __name__ == "__main__":
    main()
