"""
01_preprocess_and_split.py

Run this first. Reads data/raw/ml_ready_dataset.csv and:
  1. Interpolates the short weather-sensor outage windows (per station,
     in time order).
  2. Clips the handful of physically-impossible negative generation/power
     readings to 0.
  3. Adds a `station_capacity_kwh` feature (each station's mean generation)
     as a numeric stand-in for `station_id`, avoiding a 60-column one-hot.
  4. Drops `power(W)` as a predictor (it's ~ the target restated, so
     keeping it in the feature set would leak the answer).
  5. Splits chronologically into train / val / test.

Usage:
    python src/01_preprocess_and_split.py
"""

from common import (
    RAW_DATA_PATH, DATA_DIR, WEATHER_COLS, TARGET,
    TRAIN_END, VAL_END,
)
import pandas as pd


def load_raw(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}.\n"
            f"Place your ml_ready_dataset.csv in data/raw/ before running "
            f"this script (see README.md)."
        )
    df = pd.read_csv(path, parse_dates=["Time"])
    df = df.sort_values(["station_id", "Time"]).reset_index(drop=True)
    return df


def fix_missing_weather(df):
    before = df[WEATHER_COLS].isna().sum().sum()
    df[WEATHER_COLS] = (
        df.groupby("station_id", group_keys=False)[WEATHER_COLS]
        .apply(lambda g: g.interpolate(method="linear", limit_direction="both"))
    )
    after = df[WEATHER_COLS].isna().sum().sum()
    print(f"[weather] filled {before - after} missing weather values "
          f"({after} still missing after interpolation)")
    return df


def fix_negative_generation(df):
    n_neg = ((df[TARGET] < 0) | (df["power(W)"] < 0)).sum()
    df.loc[df[TARGET] < 0, TARGET] = 0.0
    df.loc[df["power(W)"] < 0, "power(W)"] = 0.0
    print(f"[generation] clipped {n_neg} negative reading(s) to 0.0")
    return df


def add_station_capacity_feature(df):
    df["station_capacity_kwh"] = df.groupby("station_id")[TARGET].transform("mean")
    return df


def chronological_split(df):
    train = df[df["Time"] <= TRAIN_END].copy()
    val = df[(df["Time"] > TRAIN_END) & (df["Time"] <= VAL_END)].copy()
    test = df[df["Time"] > VAL_END].copy()
    return train, val, test


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw(RAW_DATA_PATH)
    print(f"Loaded {len(df):,} rows, {df['station_id'].nunique()} stations, "
          f"{df['Time'].min()} -> {df['Time'].max()}")

    df = fix_missing_weather(df)
    df = fix_negative_generation(df)
    df = add_station_capacity_feature(df)
    df = df.drop(columns=["power(W)"])

    train, val, test = chronological_split(df)

    print("\nSplit sizes:")
    print(f"  train : {len(train):,} rows  ({train['Time'].min()} -> {train['Time'].max()})")
    print(f"  val   : {len(val):,} rows  ({val['Time'].min()} -> {val['Time'].max()})")
    print(f"  test  : {len(test):,} rows  ({test['Time'].min()} -> {test['Time'].max()})")

    train.to_csv(DATA_DIR / "train.csv", index=False)
    val.to_csv(DATA_DIR / "val.csv", index=False)
    test.to_csv(DATA_DIR / "test.csv", index=False)
    print(f"\nSaved train/val/test CSVs to {DATA_DIR}/")


if __name__ == "__main__":
    main()
