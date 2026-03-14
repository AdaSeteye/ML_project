"""
Run the full forecasting pipeline: load data, train model, evaluate, save forecast.
"""
import os
import sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.analysis.preprocessing import prepare_forecasting_data, split_time_series
from src.forecasting.train import train_forecasting_pipeline
from src.forecasting.evaluate import evaluate_predictions

def main():
    data_path = os.path.join(ROOT, "data", "demand_data.csv")
    if not os.path.isfile(data_path):
        print("Data not found. Run: python scripts/generate_data.py")
        return
    df = pd.read_csv(data_path)
    df = prepare_forecasting_data(df)
    train_df, test_df = split_time_series(df, test_ratio=0.2)
    print(f"Train: {len(train_df)} rows, Test: {len(test_df)} rows")

    result = train_forecasting_pipeline(df, test_ratio=0.2, horizon=30, model_type="ensemble")
    model = result["model"]
    forecast = result["forecast"]
    print(f"Model: {result['model_type']}")
    print("Forecast (first 10 days):")
    print(forecast.head(10).to_string(index=False))

    # Evaluate on test: predict same length as test
    pred_periods = len(test_df)
    pred_df = model.predict(periods=pred_periods)
    pred_df["date"] = pd.to_datetime(pred_df["date"])
    eval_result = evaluate_predictions(test_df, pred_df, actual_col="demand", pred_col="forecast")
    print("\nTest set metrics:", eval_result["metrics"])

if __name__ == "__main__":
    main()
