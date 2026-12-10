# Solar Energy Prediction System (Tracking vs. Fixed Panel)

Machine learning pipeline for predicting solar panel output power (`power_mW`) across **Tracking** and **Fixed** panels using time/solar-geometry features, weather data, and on-board LDR/servo sensor readings, evaluated with 5-fold date-wise cross-validation (`GroupKFold` by `date`).

## Project Structure

- `main.py` — Training and evaluation pipeline using **5-minute** median intervals (`252` clean samples across 10 dates).
- `main_1min.py` — Identical pipeline using **1-minute** median intervals (`1,107` clean samples across 10 dates) plus a side-by-side 1-min vs 5-min comparison.
- `data/morning_evening_data.csv` — Raw experimental logger & weather dataset (`7,870` rows across 10 dates).
- `models/` — Saved best-performing scikit-learn pipelines and metadata (`best_solar_model*.pkl`, `model_info*.pkl`).
- `outputs/` — Model comparison tables (`.csv`) and charts (`.png`), including `comparison_1min_vs_5min.csv` and `comparison_1min_vs_5min.png`.
- `requirements.txt` — Python dependencies.

## Setup & Usage

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

3. Run the 5-minute pipeline:
   ```powershell
   python main.py
   ```

4. Run the 1-minute pipeline and generate the 1-min vs 5-min comparison:
   ```powershell
   python main_1min.py
   ```

## Model Comparison (5-Fold `GroupKFold` by Date)

| Model | MAE 5-min (mW) | RMSE 5-min (mW) | R² 5-min | MAE 1-min (mW) | RMSE 1-min (mW) | R² 1-min |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** | **4.0806** | **6.0196** | **0.8834** | **4.7993** | 6.9972 | 0.8417 |
| **Ensemble (ET+RF+GB)** | 4.1044 | 6.0381 | 0.8821 | 4.8742 | 7.0601 | 0.8475 |
| **Extra Trees** | 4.2493 | 6.2280 | 0.8793 | 4.9211 | **6.8696** | **0.8519** |
| **Gradient Boosting** | 4.4352 | 6.4613 | 0.8593 | 5.4391 | 8.1100 | 0.8029 |
| **XGBoost** | 4.6246 | 6.9936 | 0.8391 | 5.5720 | 8.1815 | 0.7967 |
| **CatBoost** | 5.2831 | 7.3952 | 0.8371 | 5.6804 | 7.8822 | 0.8142 |
| **Linear Regression (Ridge)** | 6.3611 | 9.0773 | 0.7563 | 6.2154 | 9.1603 | 0.7428 |
| **Baseline** | 16.3122 | 19.6258 | -0.1261 | 16.5580 | 19.7277 | -0.1595 |
