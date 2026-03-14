"""
Generate sample time series data for forecasting and optimization demos.
Creates synthetic demand/sales data with trend, seasonality, and noise.
"""
import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_sample_data(
    n_days: int = 730,
    start_date: str = "2022-01-01",
    seed: int = 42,
) -> pd.DataFrame:
    np.random.seed(seed)
    dates = pd.date_range(start=start_date, periods=n_days, freq="D")

    # Trend: slow linear growth
    trend = np.linspace(100, 180, n_days) + np.random.normal(0, 5, n_days)

    # Weekly seasonality (7-day cycle)
    day_of_week = np.array([d.weekday() for d in dates])
    weekly = 20 * np.sin(2 * np.pi * day_of_week / 7)

    # Monthly seasonality (roughly 30-day cycle)
    day_of_year = np.array([d.timetuple().tm_yday for d in dates])
    monthly = 15 * np.sin(2 * np.pi * day_of_year / 30)

    # Noise
    noise = np.random.normal(0, 10, n_days)

    demand = np.maximum(10, trend + weekly + monthly + noise).round(0).astype(int)

    df = pd.DataFrame({
        "date": dates,
        "demand": demand,
        "day_of_week": day_of_week,
        "month": [d.month for d in dates],
        "year": [d.year for d in dates],
    })
    return df


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    out_path = os.path.join(data_dir, "sample_data.csv")

    df = generate_sample_data(n_days=730)
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} rows. Saved to {out_path}")


if __name__ == "__main__":
    main()
