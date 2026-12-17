from pathlib import Path
import joblib
import numpy as np
import pandas as pd


def build_inference_features(df: pd.DataFrame) -> pd.DataFrame:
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
    model_path = Path("models/best_booking_forecaster.joblib")
    data_path = Path("data/raw/sample_bookings.csv")

    if not model_path.exists():
        raise FileNotFoundError(
            f"Missing {model_path}. Run `python src/train.py` first."
        )
    if not data_path.exists():
        raise FileNotFoundError(
            f"Missing {data_path}. Run `python src/generate_data.py` first."
        )

    bundle = joblib.load(model_path)
    model = bundle["model"]
    model_name = bundle["model_name"]
    feature_cols = bundle["feature_cols"]

    raw_df = pd.read_csv(data_path)
    df = build_inference_features(raw_df)

    recent_df = df.tail(7).copy()
    preds = model.predict(recent_df[feature_cols])
    recent_df["predicted_bookings"] = np.clip(np.round(preds, 1), 0, None)

    print(f"=== Recent Predictions using {model_name} ===")
    for _, row in recent_df.iterrows():
        date_str = row["date"].strftime("%Y-%m-%d")
        actual = int(row["bookings"])
        pred = row["predicted_bookings"]
        print(f"{date_str} | Actual: {actual:>2} | Predicted: {pred:>5.1f}")


if __name__ == "__main__":
    main()