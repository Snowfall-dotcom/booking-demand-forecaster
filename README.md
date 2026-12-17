# Booking & Demand Forecaster

An end-to-end Python & Machine Learning project that forecasts daily booking volume using time-based feature engineering, a chronological train/test split, multi-model evaluation, and an interactive **Streamlit** dashboard.

## Features

- **Synthetic Data Generation (`src/generate_data.py`):** Creates a daily reservation dataset (`data/raw/sample_bookings.csv`, 699 rows) with weekday/weekend lifts, seasonal trends, and realistic noise. *(Note: Synthetic data is used as a reproducible benchmark to prototype forecasting pipelines.)*
- **Feature Engineering:** Builds calendar and lag features including `day_of_week`, `is_weekend`, `month`, `day_of_year`, `lag_1`, `lag_7`, `lag_14`, `rolling_mean_7`, and `rolling_std_7`.
- **Chronological Evaluation (`src/train.py`):** Uses an 80/20 time-ordered split (no random shuffling) to prevent future data leakage and automatically saves the best-performing estimator to `models/best_booking_forecaster.joblib`.
- **Inference Script (`src/predict.py`):** Loads the saved model bundle to generate recent daily predictions without retraining.
- **Interactive Dashboard (`app.py`):** Streamlit web app displaying KPI metrics, actual-vs.-predicted plots, model comparison tables, and a what-if scenario predictor.

## Model Comparison (Test Set)

Evaluated on the chronological holdout set using **MAE** (Mean Absolute Error) and **RMSE** (Root Mean Squared Error):

| Model | MAE | RMSE |
| :--- | :---: | :---: |
| Baseline (7-day rolling avg) | 6.51 | 7.62 |
| **Ridge** *(Selected Best)* | **3.61** | **4.48** |
| RandomForestRegressor | 3.79 | 4.83 |
| HistGradientBoostingRegressor | 3.78 | 4.70 |

**Takeaway:** Because the underlying demand signal follows structured weekday/weekend cycles, seasonality, and recent lag patterns without heavy non-linear interactions, regularized linear regression (`Ridge`) generalized slightly better than tree-based models on the test set.

## Project Structure

```text
booking-demand-forecaster/
├── app.py                   # Interactive Streamlit dashboard
├── data/
│   └── raw/                 # Generated/local CSV datasets (gitignored)
├── models/                  # Saved best model bundle (gitignored)
├── outputs/                 # Generated evaluation charts (gitignored)
├── src/
│   ├── generate_data.py     # Generates sample_bookings.csv
│   ├── train.py             # Trains, compares, and saves the best model
│   └── predict.py           # Runs inference using the saved model
├── .gitignore
├── requirements.txt
└── README.md
```

## Quick Start

1. **Install dependencies:**
   ```powershell
   python -m pip install -r requirements.txt
   ```

2. **Generate the dataset:**
   ```powershell
   python src\generate_data.py
   ```

3. **Train and compare models:**
   ```powershell
   python src\train.py
   ```
   This saves the best model to `models/best_booking_forecaster.joblib` and the forecast chart to `outputs/forecast_vs_actual.png`.

4. **Run CLI predictions:**
   ```powershell
   python src\predict.py
   ```

5. **Launch the Streamlit dashboard:**
   ```powershell
   python -m streamlit run app.py
   ```
   Open the local URL printed in the terminal (typically `http://localhost:8501`).

## Tech Stack

- **Python**
- **pandas** & **NumPy** (data manipulation & feature engineering)
- **scikit-learn** (`Ridge`, `RandomForestRegressor`, `HistGradientBoostingRegressor`, metrics)
- **joblib** (model serialization)
- **Matplotlib** (visualization)
- **Streamlit** (interactive frontend)

## Future Improvements

- Swap in a real-world public reservation CSV (e.g., Hotel Booking Demand) and document cleaning steps.
- Add multi-step forecasting (e.g., recursive 7-day ahead forecasts).
- Include holiday and payday-cycle indicators for richer seasonality modeling.

## Author

**Lyle Rivera** — Computer Science Student (Machine Learning Specialization)  
GitHub: [@Snowfall-dotcom](https://github.com/Snowfall-dotcom)