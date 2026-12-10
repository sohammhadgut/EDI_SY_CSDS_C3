# ============================================================
# SOLAR ENERGY PREDICTION - MODEL TRAINING (1-MINUTE INTERVALS)
# Tracking Panel vs Fixed Panel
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
# 1. PROJECT CONFIGURATION
# ============================================================

DATA_PATH = "data/morning_evening_data.csv"
SITE_LATITUDE_DEG = 18.52
BIN_INTERVAL = "1min"

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

RANDOM_STATE = 42

print("=" * 60)
print("SOLAR ENERGY PREDICTION SYSTEM (1-MINUTE INTERVALS)")
print("=" * 60)


# ============================================================
# 2. LOAD & CLEAN DATASET
# ============================================================

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully!")
print("Original shape:", df.shape)

df["timestamp_local"] = pd.to_datetime(
    df["timestamp_local"],
    errors="coerce"
)

df = df.dropna(subset=["timestamp_local"]).drop_duplicates().copy()
df["date"] = df["timestamp_local"].dt.date

# Keep only morning and evening readings
df = df[df["session"].isin(["Morning", "Evening"])].copy()

# Convert electrical and sensor columns to numeric
numeric_raw_cols = [
    "P_tracked_mW",
    "P_fixed_mW",
    "V_tracked_V",
    "V_fixed_V",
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

for col in numeric_raw_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove negative power values
for col in ["P_tracked_mW", "P_fixed_mW"]:
    df.loc[df[col] < 0, col] = np.nan

# Remove rows where both power measurements are unavailable
df = df.dropna(subset=["P_tracked_mW", "P_fixed_mW"], how="all")

print("Rows after basic cleaning:", len(df))
print("\nSession distribution:")
print(df["session"].value_counts())


# ============================================================
# 3. CONTINUOUS TIME & SOLAR GEOMETRY FEATURES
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
# 4. AGGREGATE READINGS INTO 1-MINUTE INTERVALS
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
    "ldr1_adc",
    "ldr2_adc",
    "ldr_fixed_adc",
    "servo_angle_deg",
    "V_tracked_V",
    "V_fixed_V",
    "P_tracked_mW",
    "P_fixed_mW",
]

data = (
    df.groupby(["date", "time_bin", "session"])[agg_columns]
    .median()
    .reset_index()
)

print("\nAggregated 1-min dataset shape:", data.shape)


# ============================================================
# 5. FILTER HARDWARE FAULTS & BUILD PANEL DATASET
# ============================================================

# Exclude open-circuit / disconnected panel readings where sunlight is high
# (high LDR reading) yet measured voltage/power collapses near zero.
tracked_valid = (
    data["P_tracked_mW"].notna()
    & (data["V_tracked_V"] > 0.5)
    & ~((data["ldr1_adc"] > 450) & (data["P_tracked_mW"] < 2.0))
)
fixed_valid = (
    data["P_fixed_mW"].notna()
    & ~((data["ldr_fixed_adc"] > 350) & (data["P_fixed_mW"] < 1.0))
)

shared_cols = [
    "date",
    "session",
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
    "ldr1_adc",
    "ldr2_adc",
    "ldr_fixed_adc",
    "servo_angle_deg",
]

# Tracking panel dataset with panel-aligned sensor interactions
tracked = data.loc[tracked_valid, shared_cols].copy()
tracked["panel_type"] = "Tracking"
tracked["panel_ldr"] = (tracked["ldr1_adc"] + tracked["ldr2_adc"]) / 2.0
tracked["panel_ldr_max"] = np.maximum(tracked["ldr1_adc"], tracked["ldr2_adc"])
tracked["ldr_diff"] = tracked["ldr1_adc"] - tracked["ldr2_adc"]
tracked["ldr_ratio"] = tracked["panel_ldr"] / (tracked["ldr_fixed_adc"] + 1.0)
tracked["servo_cos"] = np.cos(np.deg2rad(tracked["servo_angle_deg"]))
tracked["power_mW"] = data.loc[tracked_valid, "P_tracked_mW"].values

# Fixed panel dataset with panel-aligned sensor interactions
fixed = data.loc[fixed_valid, shared_cols].copy()
fixed["panel_type"] = "Fixed"
fixed["panel_ldr"] = fixed["ldr_fixed_adc"]
fixed["panel_ldr_max"] = fixed["ldr_fixed_adc"]
fixed["ldr_diff"] = 0.0
fixed["ldr_ratio"] = 1.0
fixed["servo_cos"] = 1.0
fixed["power_mW"] = data.loc[fixed_valid, "P_fixed_mW"].values

model_data = (
    pd.concat([tracked, fixed], ignore_index=True)
    .dropna(subset=["power_mW"])
    .sort_values(["date", "minute_of_day"])
    .reset_index(drop=True)
)

print("\nFinal clean model dataset (1-min):", model_data.shape)
print("Unique experiment dates:", model_data["date"].nunique())
print("\nPanel distribution:")
print(model_data["panel_type"].value_counts())


# ============================================================
# 6. DEFINE FEATURES AND TARGET
# ============================================================

numeric_features = [
    "minute_of_day",
    "tod_sin",
    "tod_cos",
    "dist_from_noon",
    "solar_elev_deg",
    "month",
    "panel_ldr",
    "panel_ldr_max",
    "ldr_diff",
    "ldr_ratio",
    "ldr1_adc",
    "ldr2_adc",
    "ldr_fixed_adc",
    "servo_angle_deg",
    "servo_cos",
    "temp_C",
    "humidity_percent",
    "pressure_hPa",
    "cloud_cover_percent",
    "wind_speed_m_s",
]

categorical_features = [
    "session",
    "panel_type",
]

feature_columns = numeric_features + categorical_features

X = model_data[feature_columns]
y = model_data["power_mW"]
groups = model_data["date"]


# ============================================================
# 7. PREPROCESSING PIPELINE
# ============================================================

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])


# ============================================================
# 8. DEFINE ALL ML MODELS + ENSEMBLE + BASELINE
# ============================================================

def make_base_trees():
    return [
        (
            "et",
            ExtraTreesRegressor(
                n_estimators=500,
                max_depth=16,
                min_samples_leaf=2,
                max_features=0.85,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        (
            "rf",
            RandomForestRegressor(
                n_estimators=400,
                max_depth=14,
                min_samples_leaf=2,
                max_features=0.85,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        (
            "gb",
            GradientBoostingRegressor(
                n_estimators=300,
                learning_rate=0.04,
                max_depth=3,
                min_samples_leaf=3,
                subsample=0.85,
                loss="huber",
                random_state=RANDOM_STATE,
            ),
        ),
    ]


models = {
    "Ensemble (ET+RF+GB)": VotingRegressor(make_base_trees()),
    "Random Forest": RandomForestRegressor(
        n_estimators=400,
        max_depth=14,
        min_samples_leaf=2,
        max_features=0.85,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "Extra Trees": ExtraTreesRegressor(
        n_estimators=500,
        max_depth=16,
        min_samples_leaf=2,
        max_features=0.85,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.04,
        max_depth=3,
        min_samples_leaf=3,
        subsample=0.85,
        loss="huber",
        random_state=RANDOM_STATE,
    ),
    "XGBoost": XGBRegressor(
        n_estimators=400,
        learning_rate=0.04,
        max_depth=4,
        min_child_weight=3,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=5,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    ),
    "CatBoost": CatBoostRegressor(
        iterations=600,
        learning_rate=0.04,
        depth=5,
        l2_leaf_reg=5,
        verbose=0,
        random_seed=RANDOM_STATE,
        allow_writing_files=False,
    ),
    "Linear Regression (Ridge)": Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=10.0, random_state=RANDOM_STATE)),
    ]),
    "Baseline": DummyRegressor(strategy="mean"),
}


# ============================================================
# 9. DATE-WISE CROSS VALIDATION (GROUP K-FOLD)
# ============================================================

unique_dates = groups.nunique()

if unique_dates < 5:
    raise ValueError(
        "At least 5 experiment dates are needed for date-wise validation."
    )

n_splits = min(5, unique_dates)
splitter = GroupKFold(n_splits=n_splits)

results = []

print(f"\nStarting 1-min model training ({n_splits}-fold GroupKFold by date)...")

for model_name, model in models.items():
    print("\nTraining:", model_name)

    mae_scores = []
    rmse_scores = []
    r2_scores = []

    for train_idx, test_idx in splitter.split(X, y, groups):
        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        pipeline = Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("model", clone(model))
        ])

        pipeline.fit(X_train, y_train)
        predictions = np.clip(pipeline.predict(X_test), 0.0, None)

        mae_scores.append(mean_absolute_error(y_test, predictions))
        rmse_scores.append(np.sqrt(mean_squared_error(y_test, predictions)))
        r2_scores.append(r2_score(y_test, predictions))

    mean_mae = float(np.mean(mae_scores))
    mean_rmse = float(np.mean(rmse_scores))
    mean_r2 = float(np.mean(r2_scores))

    results.append({
        "Model": model_name,
        "MAE": mean_mae,
        "RMSE": mean_rmse,
        "R2": mean_r2,
    })

    print(
        "MAE:", round(mean_mae, 4),
        "| RMSE:", round(mean_rmse, 4),
        "| R2:", round(mean_r2, 4)
    )


# ============================================================
# 10. COMPARE ALL MODELS (1-MINUTE)
# ============================================================

results_df = pd.DataFrame(results).sort_values(
    by=["MAE", "R2"],
    ascending=[True, False]
).reset_index(drop=True)

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON (1-MINUTE INTERVALS)")
print("=" * 60)
print(results_df.to_string(index=False))

results_df.to_csv("outputs/model_comparison_1min.csv", index=False)


# ============================================================
# 11. VISUALIZE MODEL COMPARISON (1-MINUTE)
# ============================================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].barh(results_df["Model"][::-1], results_df["MAE"][::-1], color="#2b6cb0")
axes[0].set_title("1-Min Model Comparison - MAE (Lower is Better)")
axes[0].set_xlabel("MAE (mW)")

axes[1].barh(results_df["Model"][::-1], results_df["R2"][::-1], color="#2f855a")
axes[1].set_title("1-Min Model Comparison - R2 Score (Higher is Better)")
axes[1].set_xlabel("R2 Score")
axes[1].axvline(0.0, color="gray", linestyle="--", linewidth=0.8)

plt.tight_layout()
plt.savefig("outputs/model_comparison_1min.png", dpi=300)
plt.close(fig)


# ============================================================
# 12. SELECT AND TRAIN BEST MODEL (1-MINUTE)
# ============================================================

best_row = results_df.iloc[0]
best_model_name = best_row["Model"]
best_model = clone(models[best_model_name])

print("\nBest 1-min model selected:", best_model_name)

final_pipeline = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("model", best_model)
])

final_pipeline.fit(X, y)

joblib.dump(final_pipeline, "models/best_solar_model_1min.pkl")
print("Best 1-min model saved successfully!")


# ============================================================
# 13. SAVE MODEL INFORMATION (1-MINUTE)
# ============================================================

model_info = {
    "bin_interval": BIN_INTERVAL,
    "best_model": best_model_name,
    "features": feature_columns,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "target": "power_mW",
    "cv_strategy": f"GroupKFold({n_splits}) by date",
    "cv_mae": float(best_row["MAE"]),
    "cv_rmse": float(best_row["RMSE"]),
    "cv_r2": float(best_row["R2"]),
    "unique_dates": int(unique_dates),
    "training_samples": int(len(model_data)),
    "panel_types": ["Tracking", "Fixed"],
    "sessions": ["Morning", "Evening"],
}

joblib.dump(model_info, "models/model_info_1min.pkl")


# ============================================================
# 14. COMPARE 1-MIN VS 5-MIN FOR RESEARCH PAPER (IF AVAILABLE)
# ============================================================

five_min_csv = "outputs/model_comparison.csv"
if os.path.exists(five_min_csv):
    df_5m = pd.read_csv(five_min_csv).rename(
        columns={"MAE": "MAE_5min", "RMSE": "RMSE_5min", "R2": "R2_5min"}
    )
    df_1m = results_df.rename(
        columns={"MAE": "MAE_1min", "RMSE": "RMSE_1min", "R2": "R2_1min"}
    )
    merged = pd.merge(df_5m, df_1m, on="Model", how="inner")
    merged.to_csv("outputs/comparison_1min_vs_5min.csv", index=False)

    print("\n" + "=" * 60)
    print("RESOLUTION COMPARISON: 1-MIN VS 5-MIN")
    print("=" * 60)
    print(merged.to_string(index=False))

    y_pos = np.arange(len(merged))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    axes[0].barh(y_pos + width / 2, merged["MAE_5min"], height=width, label="5-min (n=252)", color="#2b6cb0")
    axes[0].barh(y_pos - width / 2, merged["MAE_1min"], height=width, label="1-min (n=" + str(len(model_data)) + ")", color="#dd6b20")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(merged["Model"])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("MAE (mW)")
    axes[0].set_title("1-Min vs 5-Min Comparison - MAE (Lower is Better)")
    axes[0].legend()

    axes[1].barh(y_pos + width / 2, merged["R2_5min"], height=width, label="5-min (n=252)", color="#2f855a")
    axes[1].barh(y_pos - width / 2, merged["R2_1min"], height=width, label="1-min (n=" + str(len(model_data)) + ")", color="#805ad5")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(merged["Model"])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("R2 Score")
    axes[1].set_title("1-Min vs 5-Min Comparison - R2 Score (Higher is Better)")
    axes[1].axvline(0.0, color="gray", linestyle="--", linewidth=0.8)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("outputs/comparison_1min_vs_5min.png", dpi=300)
    plt.close(fig)


# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("1-MIN TRAINING COMPLETED SUCCESSFULLY")
print("=" * 60)
print("Best Model (1-min):", best_model_name)
print("CV MAE (mW):", round(float(best_row["MAE"]), 4))
print("CV RMSE (mW):", round(float(best_row["RMSE"]), 4))
print("CV R2:", round(float(best_row["R2"]), 4))
print("Training Samples (1-min):", len(model_data))
print("Experiment Dates:", unique_dates)
print("\nSaved Files:")
print("models/best_solar_model_1min.pkl")
print("models/model_info_1min.pkl")
print("outputs/model_comparison_1min.csv")
print("outputs/model_comparison_1min.png")
if os.path.exists("outputs/comparison_1min_vs_5min.csv"):
    print("outputs/comparison_1min_vs_5min.csv")
    print("outputs/comparison_1min_vs_5min.png")
