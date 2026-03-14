"""
Preprocessing and feature engineering for forecasting pipelines.
"""
import pandas as pd
import numpy as np
from typing import Tuple, Optional


def prepare_forecasting_data(
    df: pd.DataFrame,
    date_col: str = "date",
    target_col: str = "demand",
    exog_cols: Optional[list] = None,
) -> pd.DataFrame:
    """
    Prepare DataFrame for forecasting: ensure datetime index and optional features.
    """
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    out = out.sort_values(date_col).reset_index(drop=True)

    if exog_cols:
        keep = [date_col, target_col] + [c for c in exog_cols if c in out.columns]
        out = out[[c for c in keep if c in out.columns]]

    return out


def split_time_series(
    df: pd.DataFrame,
    date_col: str = "date",
    target_col: str = "demand",
    test_ratio: float = 0.2,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Time-based train/test split (no shuffle)."""
    df = df.sort_values(date_col).reset_index(drop=True)
    n = len(df)
    split_idx = int(n * (1 - test_ratio))
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]
    return train, test


def make_lagged_features(
    series: pd.Series,
    lags: list,
) -> pd.DataFrame:
    """Create lagged features for ML models (e.g. XGBoost)."""
    out = pd.DataFrame(index=series.index)
    for lag in lags:
        out[f"lag_{lag}"] = series.shift(lag)
    return out
