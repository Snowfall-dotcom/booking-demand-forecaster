from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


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


def main() -> None:
    data_path = Path("data/raw/sample_bookings.csv")
    if not data_path.exists():
        raise FileNotFoundError(
            f"Missing {data_path}. Run `python src/generate_data.py` first."
        )

    raw_df = pd.read_csv(data_path)
    df = build_features(raw_df)

    feature_cols = [
        "day_of_week",
        "is_weekend",
        "month",
        "day_of_year",
        "lag_1",
        "lag_7",
        "lag_14",
        "rolling_mean_7",
        "rolling_std_7",
    ]
    target_col = "bookings"

    # Chronological 80/20 split (no random shuffle for time-series data)
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_test, y_test = test_df[feature_cols], test_df[target_col]

    # 1. Naive baseline: 7-day rolling mean
    baseline_preds = test_df["rolling_mean_7"].to_numpy()
    baseline_mae = mean_absolute_error(y_test, baseline_preds)
    baseline_rmse = root_mean_squared_error(y_test, baseline_preds)

    # 2. Candidate ML models
    candidates = {
        "Ridge": Ridge(alpha=1.0),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=200, random_state=42),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(random_state=42),
    }

    results = [
        {
            "model": "Baseline (7-day rolling avg)",
            "mae": baseline_mae,
            "rmse": baseline_rmse,
            "preds": baseline_preds,
            "estimator": None,
        }
    ]

    for name, estimator in candidates.items():
        estimator.fit(X_train, y_train)
        preds = estimator.predict(X_test)
        results.append({
            "model": name,
            "mae": mean_absolute_error(y_test, preds),
            "rmse": root_mean_squared_error(y_test, preds),
            "preds": preds,
            "estimator": estimator,
        })

    print("=== Model Comparison (Test Set) ===")
    for r in results:
        print(f"{r['model']:<30} -> MAE: {r['mae']:.2f}, RMSE: {r['rmse']:.2f}")

    # Pick best ML model by lowest MAE
    ml_results = [r for r in results if r["estimator"] is not None]
    best = min(ml_results, key=lambda r: r["mae"])

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    best_model_path = models_dir / "best_booking_forecaster.joblib"
    joblib.dump(
        {
            "model": best["estimator"],
            "model_name": best["model"],
            "feature_cols": feature_cols,
        },
        best_model_path,
    )
    print(f"\nBest ML model: {best['model']} (saved to {best_model_path})")

    # Save actual vs. best predicted chart
    outputs_dir = Path("outputs")
    outputs_dir.mkdir(exist_ok=True)
    plt.figure(figsize=(10, 4.5))
    plt.plot(test_df["date"], y_test, label="Actual Bookings", linewidth=1.8)
    plt.plot(
        test_df["date"],
        best["preds"],
        label=f"{best['model']} Forecast",
        linestyle="--",
        linewidth=1.6,
    )
    plt.title(f"Daily Booking Forecast vs. Actual ({best['model']})")
    plt.xlabel("Date")
    plt.ylabel("Bookings")
    plt.legend()
    plt.tight_layout()
    plot_path = outputs_dir / "forecast_vs_actual.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    main()