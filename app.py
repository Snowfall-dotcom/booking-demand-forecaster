from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
import streamlit as st

st.set_page_config(
    page_title="Booking & Demand Forecaster",
    layout="wide",
)

DATA_PATH = Path("data/raw/sample_bookings.csv")
MODEL_PATH = Path("models/best_booking_forecaster.joblib")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    df["month"] = df["date"].dt.month
    df["day_of_year"] = df["date"].dt.dayofyear
    df["lag_1"] = df["bookings"].shift(1)
    df["lag_7"] = df["bookings"].shift(7)
    df["lag_14"] = df["bookings"].shift(14)
    df["rolling_mean_7"] = df["bookings"].shift(1).rolling(7).mean()
    df["rolling_std_7"] = df["bookings"].shift(1).rolling(7).std()

    return df.dropna().reset_index(drop=True)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing {DATA_PATH}. Run `python src/generate_data.py` first.")
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_saved_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def compute_model_comparison(df_featured: pd.DataFrame, feature_cols: list[str], target_col: str):
    split_idx = int(len(df_featured) * 0.8)
    train_df = df_featured.iloc[:split_idx]
    test_df = df_featured.iloc[split_idx:]

    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_test, y_test = test_df[feature_cols], test_df[target_col]

    baseline_preds = test_df["rolling_mean_7"].to_numpy()
    rows = [
        {
            "Model": "Baseline (7-day rolling avg)",
            "MAE": round(float(mean_absolute_error(y_test, baseline_preds)), 2),
            "RMSE": round(float(root_mean_squared_error(y_test, baseline_preds)), 2),
        }
    ]

    candidates = {
        "Ridge": Ridge(alpha=1.0),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=200, random_state=42),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(random_state=42),
    }

    best_preds = None
    best_name = None
    best_mae = float("inf")

    for name, est in candidates.items():
        est.fit(X_train, y_train)
        preds = est.predict(X_test)
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(root_mean_squared_error(y_test, preds))
        rows.append({"Model": name, "MAE": round(mae, 2), "RMSE": round(rmse, 2)})
        if mae < best_mae:
            best_mae = mae
            best_name = name
            best_preds = preds

    return pd.DataFrame(rows), test_df, y_test, best_preds, best_name


st.title("Booking & Demand Forecaster")
st.caption("Interactive dashboard for daily booking volume forecasting, model comparison, and scenario testing.")

try:
    raw_df = load_dataset()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

bundle = load_saved_model()
if bundle is None:
    st.error(f"Missing `{MODEL_PATH}`. Run `python src/train.py` first so the trained model bundle is available.")
    st.stop()

model = bundle["model"]
model_name = bundle["model_name"]
feature_cols = bundle["feature_cols"]

df_featured = build_features(raw_df)
comp_df, test_df, y_test, best_preds, best_name = compute_model_comparison(
    df_featured, feature_cols, "bookings"
)

# Top KPIs
ridge_row = comp_df[comp_df["Model"] == model_name].iloc[0]
base_row = comp_df[comp_df["Model"] == "Baseline (7-day rolling avg)"].iloc[0]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Active Model", model_name)
col2.metric("Test MAE", f"{ridge_row['MAE']:.2f}", f"{ridge_row['MAE'] - base_row['MAE']:.2f} vs baseline")
col3.metric("Test RMSE", f"{ridge_row['RMSE']:.2f}", f"{ridge_row['RMSE'] - base_row['RMSE']:.2f} vs baseline")
col4.metric("Dataset Rows", f"{len(raw_df):,}")

st.divider()

# Forecast vs Actual Chart + Model Comparison Table
left_col, right_col = st.columns([1.45, 1])

with left_col:
    st.subheader("Actual vs. Predicted (Test Set)")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(pd.to_datetime(test_df["date"]), y_test, label="Actual Bookings", linewidth=1.8)
    ax.plot(
        pd.to_datetime(test_df["date"]),
        best_preds,
        label=f"{best_name} Forecast",
        linestyle="--",
        linewidth=1.6,
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Bookings")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with right_col:
    st.subheader("Model Comparison (Test Set)")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)
    st.caption("Lower MAE and RMSE indicate closer daily booking forecasts on the chronological holdout set.")

st.divider()

# Interactive Scenario Tester
st.subheader("Interactive What-If Predictor")
st.write("Adjust recent booking history and calendar features to test a single-day forecast.")

latest = df_featured.iloc[-1]
c1, c2, c3 = st.columns(3)

with c1:
    day_of_week = st.selectbox(
        "Day of Week",
        options=list(range(7)),
        index=int(latest["day_of_week"]),
        format_func=lambda d: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][d],
    )
    month = st.slider("Month", min_value=1, max_value=12, value=int(latest["month"]))
    day_of_year = st.slider("Day of Year", min_value=1, max_value=366, value=int(latest["day_of_year"]))

with c2:
    lag_1 = st.number_input("Yesterday's Bookings (lag_1)", min_value=0.0, value=float(latest["lag_1"]), step=1.0)
    lag_7 = st.number_input("Bookings 7 Days Ago (lag_7)", min_value=0.0, value=float(latest["lag_7"]), step=1.0)
    lag_14 = st.number_input("Bookings 14 Days Ago (lag_14)", min_value=0.0, value=float(latest["lag_14"]), step=1.0)

with c3:
    rolling_mean_7 = st.number_input(
        "Prior 7-Day Avg (rolling_mean_7)",
        min_value=0.0,
        value=float(latest["rolling_mean_7"]),
        step=0.5,
    )
    rolling_std_7 = st.number_input(
        "Prior 7-Day Std Dev (rolling_std_7)",
        min_value=0.0,
        value=round(float(latest["rolling_std_7"]), 2),
        step=0.25,
    )
    is_weekend = 1 if day_of_week >= 4 else 0
    st.info(f"Weekend indicator (`is_weekend`): **{is_weekend}**")

input_df = pd.DataFrame(
    [
        {
            "day_of_week": day_of_week,
            "is_weekend": is_weekend,
            "month": month,
            "day_of_year": day_of_year,
            "lag_1": lag_1,
            "lag_7": lag_7,
            "lag_14": lag_14,
            "rolling_mean_7": rolling_mean_7,
            "rolling_std_7": rolling_std_7,
        }
    ]
)[feature_cols]

pred_value = float(np.clip(model.predict(input_df)[0], 0.0, None))
st.success(f"Estimated Bookings for Scenario: **{pred_value:.1f}** (using `{model_name}`)")

with st.expander("Recent 7-Day Actual vs. Model Predictions"):
    recent_df = df_featured.tail(7).copy()
    recent_df["predicted_bookings"] = np.clip(np.round(model.predict(recent_df[feature_cols]), 1), 0, None)
    recent_df["date"] = recent_df["date"].dt.strftime("%Y-%m-%d")
    st.dataframe(
        recent_df[["date", "bookings", "predicted_bookings", "is_weekend", "rolling_mean_7"]],
        use_container_width=True,
        hide_index=True,
    )