"""
Training pipeline for forecasting models.
"""
import os
import pandas as pd
from typing import Optional, Dict, Any

from .models import ProphetForecaster, ARIMAForecaster, XGBoostForecaster, EnsembleForecaster
from ..analysis.preprocessing import prepare_forecasting_data, split_time_series


def train_forecasting_pipeline(
    df: pd.DataFrame,
    date_col: str = "date",
    target_col: str = "demand",
    test_ratio: float = 0.2,
    horizon: int = 30,
    model_type: str = "ensemble",
) -> Dict[str, Any]:
    """
    Train a forecasting model and return the fitted model plus metadata.
    """
    df = prepare_forecasting_data(df, date_col=date_col, target_col=target_col)
    train_df, test_df = split_time_series(df, date_col=date_col, target_col=target_col, test_ratio=test_ratio)

    model_map = {
        "prophet": ProphetForecaster,
        "arima": ARIMAForecaster,
        "xgboost": XGBoostForecaster,
        "ensemble": EnsembleForecaster,
    }
    if model_type not in model_map:
        model_type = "ensemble"
    try:
        model = model_map[model_type]()
    except ImportError as e:
        print(f"Falling back to ensemble. {e}")
        model = EnsembleForecaster()

    model.fit(train_df, date_col=date_col, target_col=target_col)
    forecast_df = model.predict(periods=horizon)

    return {
        "model": model,
        "model_type": model_type,
        "train_size": len(train_df),
        "test_size": len(test_df),
        "forecast": forecast_df,
        "last_train_date": str(train_df[date_col].max()),
    }
