# AI-Based Smart Solar Energy Prediction & Monitoring System

Predicting solar panel output from sensor, weather and time data, with an Arduino-based prototype that compares a **sun-tracking** panel against a **fixed** panel.

## What is inside

| Part | What it does | Data used |
|---|---|---|
| [`Dataset/`](Dataset) | Arduino tracker firmware, panel logger and weather logger | Our own prototype |
| [`Prediction DashBoard/`](Prediction%20DashBoard) | Estimates panel power (mW) and compares models | 10 experiment dates (Oct–Nov 2026), Pune |
| [`Forecasting DashBoard/`](Forecasting%20DashBoard) | Predicts hourly rooftop generation (kWh) and raises alerts | HKUST rooftop PV dataset (60 stations, 2021–2023) |

The two dashboards use **different datasets and units**, so their scores should not be compared with each other.

```mermaid
flowchart LR
  A[LDRs + servo + INA219] --> B[Arduino]
  B --> C[panel.py logger]
  D[OpenWeatherMap] --> E[code.py logger]
  C --> F[Merged CSV]
  E --> F
  F --> G[ML models] --> H[Prediction dashboard]
  I[HKUST PV data] --> J[RF / XGBoost] --> K[Forecasting dashboard + alerts]
```

## Screenshots

### Prediction dashboard
**Model comparison overview**
![Overview](docs/screenshots/prediction_overview.png)

**Live prediction, 5-minute model**
![5-minute prediction](docs/screenshots/prediction_5min.png)

**Live prediction, 1-minute model**
![1-minute prediction](docs/screenshots/prediction_1min.png)

**Weather + time only forecast**
![Day-ahead forecast](docs/screenshots/prediction_dayahead.png)

**Actual vs predicted by date** (dates were also used to train the final model, so this shows fit, not test accuracy)
![Date explorer](docs/screenshots/prediction_date_explorer.png)

### Forecasting dashboard
**Alerts and recommendations**
![Alerts](docs/screenshots/forecasting_alerts.png)

**Validation** (the fixed vs tracked section here is **synthetic demo data**)
![Validation](docs/screenshots/forecasting_validation.png)

## Hardware

| Component | Connection |
|---|---|
| Left / right tracking LDRs | A0 / A1 |
| Fixed-panel LDR | A2 |
| Servo motor | D10 |
| INA219 (fixed panel) | I2C `0x40` |
| INA219 (tracking panel) | I2C `0x41` |

Arduino libraries: `Adafruit INA219`, `Servo`, `Wire`.

## How to run

Use Python 3.10 or newer.

```bash
git clone https://github.com/sohammhadgut/EDI_SY_CSDS_C3.git
cd EDI_SY_CSDS_C3
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

### Prediction dashboard
Trained models are included, so it runs directly.

```bash
cd "Prediction DashBoard"
pip install -r requirements.txt
python dashboard.py              # opens http://127.0.0.1:8501
```

To retrain: `python main.py`, `python main_1min.py`, `python main_weather_dayahead.py`.

### Forecasting dashboard
The HKUST dataset and trained models are **not** in this repository. Place `ml_ready_dataset.csv` in `Forecasting DashBoard/data/raw/`, then:

```bash
cd "Forecasting DashBoard"
pip install -r requirements.txt
python src/01_preprocess_and_split.py
python src/02_train_random_forest.py
python src/03_train_xgboost.py
python src/04_compare_and_feature_importance.py
python src/05_alert_recommendation_engine.py
python src/06_hardware_validation.py
streamlit run dashboard/app.py
```

The Alerts and Validation pages work from the saved outputs. The Forecast page needs the steps above.

### Data collection
```bash
cd Dataset
pip install pyserial openpyxl requests
python panel.py    # set PORT to your Arduino's serial port first
python code.py     # set your own OpenWeatherMap API key first (do not commit it)
```

## Results

### Prediction dashboard (5-fold `GroupKFold` by date)
`GroupKFold` keeps all readings of one day together, so a day is never in both training and testing.

| Task | Samples | Best model | MAE | R² |
|---|---|---|---|---|
| Sensor + weather, 5-min | 252 | Random Forest | 4.08 mW | 0.883 |
| Sensor + weather, 1-min | 1,107 | Lowest MAE: Random Forest / highest R²: Extra Trees | 4.80 mW | 0.842 / 0.852 |
| Weather + time only, fixed panel | 131 | Extra Trees (lowest MAE) | 5.02 mW | 0.471 |

MAE is the average size of the error. R² is how much of the variation the model explains (1 is perfect).

### Forecasting dashboard (validation: January–June 2023)

| Model | MAE (kWh) | RMSE (kWh) | R² |
|---|---|---|---|
| Linear baseline (irradiance only) | 6.29 | 10.68 | 0.191 |
| Random Forest | 3.27 | 6.26 | 0.722 |
| **XGBoost** | **3.01** | **5.71** | **0.769** |

## Limitations

- The sensor models use LDR readings taken at the same moment as the power. They **estimate current power**; they do not forecast the future.
- The weather + time model was trained on observed weather. Real day-ahead use would need forecast weather.
- Its values in Watts are the lab panel's mW multiplied by an assumed factor (5 W per mW). This is an illustration, not a measurement of a large panel.
- Our dataset is small (10 dates, two months).
- The fixed vs tracked result in the Forecasting dashboard is synthetic. Real prototype logs are not yet converted to its input format.
- `station_capacity_kwh` is calculated using all data, including test data, so forecasting scores may be optimistic.

## Future work

- Feed the real prototype log into the hardware validation script.
- Calculate station capacity from training data only.
- Collect data across more days, hours and weather conditions.
- Add the script that merges panel and weather logs.
