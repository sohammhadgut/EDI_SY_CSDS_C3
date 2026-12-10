# ============================================================
# SOLAR ENERGY PREDICTION - DAY-AHEAD FORECAST (WEATHER + TIME ONLY)
# Static (Fixed) Panel Readings Scaled to Real-World PV Power (Watts)
# ============================================================

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestRegressor,
    GradientBoostingRegressor,
    VotingRegressor
)

from sklearn.linear_model import Ridge
from sklearn.dummy import DummyRegressor

from xgboost import XGBRegressor
from catboost import CatBoostRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. PROJECT CONFIGURATION & REAL-WORLD POWER SCALING
# ============================================================

DATA_PATH = "data/morning_evening_data.csv"
SITE_LATITUDE_DEG = 18.52
BIN_INTERVAL = "5min"
RANDOM_STATE = 42

# Prototype static solar cell outputs ~0.5 - 66 mW (0.0005 - 0.066 W).
# Scaling factor of 5000x panel capacity (0.001 W/mW * 5000 = 5.0 W per mW)
# maps the ~66 mW lab cell peak to a ~330 W commercial rooftop PV module.
# Note: Linear scaling preserves R2 identically and scales MAE/RMSE into Watts.
PANEL_CAPACITY_MULTIPLIER = 5000
MW_TO_SCALED_WATTS = 0.001 * PANEL_CAPACITY_MULTIPLIER  # 5.0 W per mW

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

print("=" * 65)
print("SOLAR DAY-AHEAD FORECAST (WEATHER + TIME ONLY | STATIC PANEL)")
print(f"Power Scaling: 1 mW -> {MW_TO_SCALED_WATTS:.1f} W "
      f"(x{PANEL_CAPACITY_MULTIPLIER} capacity equivalent)")
print("=" * 65)


# ============================================================
# 2. LOAD & CLEAN STATIC PANEL DATASET
# ============================================================

df = pd.read_csv(DATA_PATH)
print("\nDataset loaded successfully! Original shape:", df.shape)

df["timestamp_local"] = pd.to_datetime(
    df["timestamp_local"],
    errors="coerce"
)
df = df.dropna(subset=["timestamp_local"]).drop_duplicates().copy()
df["date"] = df["timestamp_local"].dt.date

# Keep only morning and evening sessions
df = df[df["session"].isin(["Morning", "Evening"])].copy()

numeric_raw_cols = [
    "P_fixed_mW",
    "ldr_fixed_adc",
    "temp_C",
    "humidity_percent",
    "pressure_hPa",
    "cloud_cover_percent",
    "wind_speed_m_s",
]

for col in numeric_raw_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df.loc[df["P_fixed_mW"] < 0, "P_fixed_mW"] = np.nan


# ============================================================
# 3. DAY-AHEAD TIME & SOLAR GEOMETRY FEATURES (NO SENSOR INPUTS)
# ============================================================

df["minute_of_day"] = (
    df["timestamp_local"].dt.hour * 60.0
    + df["timestamp_local"].dt.minute
    + df["timestamp_local"].dt.second / 60.0
)
df["tod_sin"] = np.sin(2 * np.pi * df["minute_of_day"] / 1440.0)
df["tod_cos"] = np.cos(2 * np.pi * df["minute_of_day"] / 1440.0)
df["dist_from_noon"] = np.abs(df["minute_of_day"] - 720.0)
df["month"] = df["timestamp_local"].dt.month

day_of_year = df["timestamp_local"].dt.day_of_year
declination_deg = 23.44 * np.sin(2 * np.pi * (day_of_year - 81) / 365.0)
hour_angle_deg = (df["minute_of_day"] - 720.0) / 4.0
sin_elev = (
    np.sin(np.deg2rad(SITE_LATITUDE_DEG)) * np.sin(np.deg2rad(declination_deg))
    + np.cos(np.deg2rad(SITE_LATITUDE_DEG))
    * np.cos(np.deg2rad(declination_deg))
    * np.cos(np.deg2rad(hour_angle_deg))
)
df["solar_elev_deg"] = np.rad2deg(np.arcsin(np.clip(sin_elev, -1.0, 1.0)))


# ============================================================
# 4. AGGREGATE INTO 5-MINUTE INTERVALS & FILTER VALID STATIC DATA
# ============================================================

df["time_bin"] = df["timestamp_local"].dt.floor(BIN_INTERVAL)

agg_columns = [
    "minute_of_day",
    "tod_sin",
    "tod_cos",
    "dist_from_noon",
    "solar_elev_deg",
    "month",
    "temp_C",
    "humidity_percent",
    "pressure_hPa",
    "cloud_cover_percent",
    "wind_speed_m_s",
    "ldr_fixed_adc",
    "P_fixed_mW",
]

data = (
    df.groupby(["date", "time_bin", "session"])[agg_columns]
    .median()
    .reset_index()
)

# Filter out disconnected/faulted static readings (e.g., 2026-10-24 zero power)
# and dates missing weather observations (e.g., 2026-11-08).
# Note: ldr_fixed_adc is used ONLY here for fault cleaning, NOT as a model feature.
valid_static = (
    data["P_fixed_mW"].notna()
    & (data["P_fixed_mW"] > 0.0)
    & ~((data["ldr_fixed_adc"] > 350) & (data["P_fixed_mW"] < 1.0))
    & data["temp_C"].notna()
)

model_data = data.loc[valid_static].sort_values(
    ["date", "minute_of_day"]
).reset_index(drop=True)

# Scale prototype mW to realistic rooftop PV Watts
model_data["power_W"] = model_data["P_fixed_mW"] * MW_TO_SCALED_WATTS

print("\nClean static panel 5-min samples:", len(model_data))
print("Unique experiment dates:", model_data["date"].nunique())
print(
    f"Scaled static power range: {model_data['power_W'].min():.2f} W "
    f"to {model_data['power_W'].max():.2f} W "
    f"(mean {model_data['power_W'].mean():.2f} W)"
)


# ============================================================
# 5. DEFINE WEATHER + TIME-ONLY FEATURES AND TARGET
# ============================================================

numeric_features = [
    "minute_of_day",
    "tod_sin",
    "tod_cos",
    "dist_from_noon",
    "solar_elev_deg",
    "month",
    "temp_C",
    "humidity_percent",
    "pressure_hPa",
    "cloud_cover_percent",
    "wind_speed_m_s",
]

categorical_features = ["session"]
feature_columns = numeric_features + categorical_features

X = model_data[feature_columns]
y = model_data["power_W"]
groups = model_data["date"]


# ============================================================
# 6. PREPROCESSING PIPELINE
# ============================================================

preprocessor = ColumnTransformer([
    ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_features),
    (
        "categorical",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]),
        categorical_features,
    ),
])


# ============================================================
# 7. DEFINE REGULARIZED MODELS FOR SMALL-DATE DAY-AHEAD FORECAST
# ============================================================

models = {
    "Ensemble (ET+Ridge)": VotingRegressor([
        (
            "et",
            ExtraTreesRegressor(
                n_estimators=300,
                max_depth=8,
                min_samples_leaf=3,
                max_features=0.8,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        (
            "ridge",
            Pipeline([
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=20.0, random_state=RANDOM_STATE)),
            ]),
        ),
    ]),
    "Extra Trees": ExtraTreesRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=3,
        max_features=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "Linear Regression (Ridge)": Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=20.0, random_state=RANDOM_STATE)),
    ]),
    "CatBoost": CatBoostRegressor(
        iterations=250,
        learning_rate=0.025,
        depth=3,
        l2_leaf_reg=15,
        verbose=0,
        random_seed=RANDOM_STATE,
        allow_writing_files=False,
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=120,
        learning_rate=0.025,
        max_depth=2,
        min_samples_leaf=6,
        subsample=0.8,
        loss="huber",
        random_state=RANDOM_STATE,
    ),
    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=3,
        max_features=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "XGBoost": XGBRegressor(
        n_estimators=150,
        learning_rate=0.025,
        max_depth=2,
        min_child_weight=6,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_lambda=15,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "Baseline": DummyRegressor(strategy="mean"),
}


# ============================================================
# 8. DATE-WISE CROSS VALIDATION (POOLED OUT-OF-FOLD GROUP K-FOLD)
# ============================================================
# Using pooled out-of-fold predictions across all unseen dates avoids
# instability when a single held-out date has very few bins (e.g. 4 bins).

unique_dates = groups.nunique()
n_splits = min(5, unique_dates)
splitter = GroupKFold(n_splits=n_splits)

results = []
oof_predictions_by_model = {}

print(f"\nStarting day-ahead training ({n_splits}-fold GroupKFold by date)...")

for model_name, model in models.items():
    oof_pred = np.zeros(len(model_data), dtype=float)

    for train_idx, test_idx in splitter.split(X, y, groups):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train = y.iloc[train_idx]

        pipeline = Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("model", clone(model)),
        ])
        pipeline.fit(X_train, y_train)
        oof_pred[test_idx] = np.clip(pipeline.predict(X_test), 0.0, None)

    mae_w = float(mean_absolute_error(y, oof_pred))
    rmse_w = float(np.sqrt(mean_squared_error(y, oof_pred)))
    r2 = float(r2_score(y, oof_pred))

    oof_predictions_by_model[model_name] = oof_pred
    results.append({
        "Model": model_name,
        "MAE_W": mae_w,
        "RMSE_W": rmse_w,
        "MAE_raw_mW": mae_w / MW_TO_SCALED_WATTS,
        "RMSE_raw_mW": rmse_w / MW_TO_SCALED_WATTS,
        "R2": r2,
    })

    print(
        f"  {model_name:26s} | MAE: {mae_w:6.2f} W ({mae_w / MW_TO_SCALED_WATTS:5.2f} mW) "
        f"| RMSE: {rmse_w:6.2f} W | R2: {r2:6.4f}"
    )


# ============================================================
# 9. COMPARE MODELS & SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results).sort_values(
    by=["MAE_W", "R2"],
    ascending=[True, False]
).reset_index(drop=True)

print("\n" + "=" * 65)
print("DAY-AHEAD STATIC PANEL COMPARISON (WEATHER + TIME ONLY)")
print("=" * 65)
print(results_df.to_string(index=False))

results_df.to_csv("outputs/model_comparison_weather_dayahead.csv", index=False)


# ============================================================
# 10. VISUALIZE MODEL COMPARISON & ACTUAL VS PREDICTED
# ============================================================

best_row = results_df.iloc[0]
best_model_name = best_row["Model"]
best_oof = oof_predictions_by_model[best_model_name]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].barh(results_df["Model"][::-1], results_df["MAE_W"][::-1], color="#2b6cb0")
axes[0].set_title("Day-Ahead Static Panel - MAE (Watts)")
axes[0].set_xlabel("MAE (W)")

axes[1].barh(results_df["Model"][::-1], results_df["R2"][::-1], color="#2f855a")
axes[1].set_title("Day-Ahead Static Panel - Out-of-Fold R2")
axes[1].set_xlabel("R2 Score")
axes[1].axvline(0.0, color="gray", linestyle="--", linewidth=0.8)

axes[2].scatter(y, best_oof, alpha=0.7, color="#805ad5", edgecolors="white", linewidth=0.5)
max_val = max(float(y.max()), float(best_oof.max())) * 1.05
axes[2].plot([0, max_val], [0, max_val], "k--", linewidth=1.0, label="Ideal (y = x)")
axes[2].set_title(f"Actual vs. Predicted ({best_model_name})")
axes[2].set_xlabel("Actual Scaled Power (W)")
axes[2].set_ylabel("Predicted Scaled Power (W)")
axes[2].legend()

plt.tight_layout()
plt.savefig("outputs/model_comparison_weather_dayahead.png", dpi=300)
plt.close(fig)


# ============================================================
# 11. TRAIN FINAL BEST MODEL & SAVE ARTIFACTS
# ============================================================

final_pipeline = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("model", clone(models[best_model_name])),
])
final_pipeline.fit(X, y)

joblib.dump(final_pipeline, "models/best_solar_model_weather_dayahead.pkl")

# Also export scaled OOF predictions per timestamp for paper plotting/analysis
oof_df = model_data[["date", "time_bin", "session", "P_fixed_mW", "power_W"]].copy()
oof_df["predicted_power_W"] = best_oof
oof_df.to_csv("outputs/oof_predictions_weather_dayahead.csv", index=False)

model_info = {
    "mode": "day_ahead_weather_time_only_static_panel",
    "bin_interval": BIN_INTERVAL,
    "panel_capacity_multiplier": PANEL_CAPACITY_MULTIPLIER,
    "mw_to_scaled_watts": MW_TO_SCALED_WATTS,
    "target_unit": "W (scaled from static panel P_fixed_mW)",
    "best_model": best_model_name,
    "features": feature_columns,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "target": "power_W",
    "cv_strategy": f"Pooled OOF GroupKFold({n_splits}) by date",
    "cv_mae_W": float(best_row["MAE_W"]),
    "cv_rmse_W": float(best_row["RMSE_W"]),
    "cv_r2": float(best_row["R2"]),
    "unique_dates": int(unique_dates),
    "training_samples": int(len(model_data)),
}
joblib.dump(model_info, "models/model_info_weather_dayahead.pkl")

print("\n" + "=" * 65)
print("DAY-AHEAD STATIC PANEL TRAINING COMPLETED")
print("=" * 65)
print("Best Model:", best_model_name)
print(f"CV MAE: {best_row['MAE_W']:.2f} W ({best_row['MAE_raw_mW']:.2f} mW unscaled)")
print(f"CV RMSE: {best_row['RMSE_W']:.2f} W ({best_row['RMSE_raw_mW']:.2f} mW unscaled)")
print(f"CV R2: {best_row['R2']:.4f}")
print("\nSaved Files:")
print("models/best_solar_model_weather_dayahead.pkl")
print("models/model_info_weather_dayahead.pkl")
print("outputs/model_comparison_weather_dayahead.csv")
print("outputs/model_comparison_weather_dayahead.png")
print("outputs/oof_predictions_weather_dayahead.csv")
