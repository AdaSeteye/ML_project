"""
Evaluation metrics for forecasting.
"""
import pandas as pd
import numpy as np
from typing import Dict, Any


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, MAPE (avoid div by zero)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true, y_pred = y_true[mask], y_pred[mask]
    if len(y_true) == 0:
        return {"mae": np.nan, "rmse": np.nan, "mape": np.nan}

    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    safe = y_true != 0
    mape = np.mean(np.abs((y_true[safe] - y_pred[safe]) / y_true[safe])) * 100 if np.any(safe) else np.nan
    return {"mae": float(mae), "rmse": float(rmse), "mape": float(mape)}


def evaluate_predictions(
    actual: pd.DataFrame,
    predicted: pd.DataFrame,
    date_col: str = "date",
    actual_col: str = "demand",
    pred_col: str = "forecast",
) -> Dict[str, Any]:
    """Align actual vs predicted by date and compute metrics."""
    actual = actual.copy()
    actual[date_col] = pd.to_datetime(actual[date_col])
    predicted = predicted.copy()
    predicted[date_col] = pd.to_datetime(predicted[date_col])
    merged = actual[[date_col, actual_col]].merge(
        predicted[[date_col, pred_col]], on=date_col, how="inner"
    )
    if merged.empty:
        return {"metrics": {}, "n_matched": 0}
    metrics = compute_metrics(merged[actual_col].values, merged[pred_col].values)
    return {"metrics": metrics, "n_matched": len(merged)}
