from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", "2026-11-30", freq="D")

    rows = []
    for dt in dates:
        dow = dt.dayofweek  # 0=Mon ... 6=Sun
        weekend_boost = 12 if dow >= 4 else 0
        seasonal_wave = 8 * np.sin(2 * np.pi * dt.dayofyear / 365.25)
        noise = rng.normal(0, 4)
        bookings = max(0, round(25 + weekend_boost + seasonal_wave + noise))
        rows.append({
            "date": dt.strftime("%Y-%m-%d"),
            "day_of_week": dow,
            "is_weekend": int(dow >= 4),
            "bookings": bookings,
        })

    out_path = Path("data/raw/sample_bookings.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Saved {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
