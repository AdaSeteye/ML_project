"""
Exploratory Data Analysis utilities for time series and decision data.
"""
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any


def compute_summary_stats(df: pd.DataFrame, date_col: str = "date", target_col: str = "demand") -> Dict[str, Any]:
    """Compute summary statistics for forecasting dataset."""
    if date_col not in df.columns or target_col not in df.columns:
        raise ValueError(f"Required columns: {date_col}, {target_col}")

    series = df[target_col]
    return {
        "n_observations": len(df),
        "date_range": (str(df[date_col].min()), str(df[date_col].max())),
        "mean": float(series.mean()),
        "std": float(series.std()),
        "min": int(series.min()),
        "max": int(series.max()),
        "median": float(series.median()),
        "missing_count": int(series.isna().sum()),
    }


def run_eda_summary(
    df: pd.DataFrame,
    date_col: str = "date",
    target_col: str = "demand",
) -> Dict[str, Any]:
    """
    Run a full EDA summary: stats, basic trend, and seasonality hints.
    """
    stats = compute_summary_stats(df, date_col=date_col, target_col=target_col)

    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    series = df.set_index(date_col)[target_col]

    # Simple trend: compare first vs last 30 days
    n = len(series)
    if n >= 60:
        first_30 = series.iloc[:30].mean()
        last_30 = series.iloc[-30:].mean()
        stats["trend_hint"] = "up" if last_30 > first_30 * 1.05 else ("down" if last_30 < first_30 * 0.95 else "stable")
    else:
        stats["trend_hint"] = "insufficient_data"

    # Weekly aggregation if we have day_of_week
    if "day_of_week" in df.columns:
        by_dow = df.groupby("day_of_week")[target_col].agg(["mean", "std"]).round(2)
        stats["by_day_of_week"] = by_dow.to_dict()

    return stats
