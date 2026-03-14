"""
Forecasting models: Prophet, ARIMA, XGBoost, and Ensemble.
"""
import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, List

# Optional imports with fallbacks for environments without prophet/statsmodels
try:
    from prophet import Prophet
    HAS_PROPHET = True
except ImportError:
    HAS_PROPHET = False

try:
    from statsmodels.tsa.arima.model import ARIMA
    HAS_ARIMA = True
except ImportError:
    HAS_ARIMA = False

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


class BaseForecaster(ABC):
    @abstractmethod
    def fit(self, df: pd.DataFrame, date_col: str = "date", target_col: str = "demand") -> "BaseForecaster":
        pass

    @abstractmethod
    def predict(self, periods: int) -> pd.DataFrame:
        pass


class ProphetForecaster(BaseForecaster):
    """Facebook Prophet for time series with seasonality."""

    def __init__(self, yearly_seasonality: bool = True, weekly_seasonality: bool = True):
        if not HAS_PROPHET:
            raise ImportError("Install prophet: pip install prophet")
        self.model = Prophet(yearly_seasonality=yearly_seasonality, weekly_seasonality=weekly_seasonality)
        self.last_date: Optional[pd.Timestamp] = None

    def fit(self, df: pd.DataFrame, date_col: str = "date", target_col: str = "demand") -> "ProphetForecaster":
        train_df = df[[date_col, target_col]].rename(columns={date_col: "ds", target_col: "y"})
        train_df["ds"] = pd.to_datetime(train_df["ds"])
        self.model.fit(train_df)
        self.last_date = train_df["ds"].max()
        return self

    def predict(self, periods: int) -> pd.DataFrame:
        future = self.model.make_future_dataframe(periods=periods, freq="D")
        pred = self.model.predict(future)
        pred = pred[["ds", "yhat"]].tail(periods).rename(columns={"ds": "date", "yhat": "forecast"})
        pred["date"] = pd.to_datetime(pred["date"])
        return pred.reset_index(drop=True)


class ARIMAForecaster(BaseForecaster):
    """ARIMA model for univariate time series."""

    def __init__(self, order: tuple = (5, 1, 0)):
        if not HAS_ARIMA:
            raise ImportError("Install statsmodels: pip install statsmodels")
        self.order = order
        self.model = None
        self.last_date: Optional[pd.Timestamp] = None
        self.freq = "D"

    def fit(self, df: pd.DataFrame, date_col: str = "date", target_col: str = "demand") -> "ARIMAForecaster":
        series = df.set_index(pd.to_datetime(df[date_col]))[target_col].sort_index()
        self.model = ARIMA(series, order=self.order).fit()
        self.last_date = series.index.max()
        return self

    def predict(self, periods: int) -> pd.DataFrame:
        forecast = self.model.forecast(steps=periods)
        dates = pd.date_range(start=self.last_date + pd.Timedelta(days=1), periods=periods, freq=self.freq)
        return pd.DataFrame({"date": dates, "forecast": forecast.values})


class XGBoostForecaster(BaseForecaster):
    """XGBoost on lagged and calendar features."""

    def __init__(self, lags: Optional[List[int]] = None, n_estimators: int = 100):
        if not HAS_XGB:
            raise ImportError("Install xgboost: pip install xgboost")
        self.lags = lags or [1, 7, 14, 28]
        self.n_estimators = n_estimators
        self.model = None
        self.last_date: Optional[pd.Timestamp] = None
        self.last_values: Optional[np.ndarray] = None

    def _features(self, df: pd.DataFrame, date_col: str, target_col: str) -> pd.DataFrame:
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col).reset_index(drop=True)
        X = pd.DataFrame()
        for lag in self.lags:
            X[f"lag_{lag}"] = df[target_col].shift(lag).values
        X["day_of_week"] = df[date_col].dt.weekday.values
        X["month"] = df[date_col].dt.month.values
        X["day_of_year"] = df[date_col].dt.dayofyear.values
        return X

    def fit(self, df: pd.DataFrame, date_col: str = "date", target_col: str = "demand") -> "XGBoostForecaster":
        X = self._features(df, date_col, target_col)
        y = df[target_col].values
        # Drop rows with NaN from lags
        mask = ~np.isnan(X).any(axis=1)
        X_clean = X[mask].astype(np.float32)
        y_clean = y[mask]
        self.model = xgb.XGBRegressor(n_estimators=self.n_estimators, random_state=42)
        self.model.fit(X_clean, y_clean)
        self.last_date = pd.to_datetime(df[date_col]).max()
        self.last_values = df[target_col].values[-max(self.lags):][::-1]  # last values for lags
        return self

    def predict(self, periods: int) -> pd.DataFrame:
        dates = pd.date_range(start=self.last_date + pd.Timedelta(days=1), periods=periods, freq="D")
        preds = []
        history = list(self.last_values)  # copy
        for i in range(periods):
            d = dates[i]
            row = {}
            for j, lag in enumerate(self.lags):
                idx = min(lag - 1, len(history) - 1)
                row[f"lag_{lag}"] = history[idx] if idx >= 0 else history[0]
            row["day_of_week"] = d.weekday()
            row["month"] = d.month
            row["day_of_year"] = d.timetuple().tm_yday
            X = pd.DataFrame([row])
            y_pred = self.model.predict(X)[0]
            preds.append(y_pred)
            history = [y_pred] + history[:-1]
        return pd.DataFrame({"date": dates, "forecast": np.array(preds)})


class EnsembleForecaster(BaseForecaster):
    """Simple average of multiple forecasters."""

    def __init__(self, forecasters: Optional[List[BaseForecaster]] = None):
        if forecasters is None:
            self.forecasters: List[BaseForecaster] = []
            if HAS_PROPHET:
                self.forecasters.append(ProphetForecaster())
            if HAS_ARIMA:
                self.forecasters.append(ARIMAForecaster(order=(3, 1, 0)))
            if HAS_XGB:
                self.forecasters.append(XGBoostForecaster())
        else:
            self.forecasters = forecasters

    def fit(self, df: pd.DataFrame, date_col: str = "date", target_col: str = "demand") -> "EnsembleForecaster":
        for f in self.forecasters:
            try:
                f.fit(df, date_col=date_col, target_col=target_col)
            except Exception as e:
                print(f"Ensemble: skipped one model: {e}")
        return self

    def predict(self, periods: int) -> pd.DataFrame:
        preds = []
        for f in self.forecasters:
            try:
                p = f.predict(periods)
                preds.append(p)
            except Exception:
                continue
        if not preds:
            raise RuntimeError("No ensemble member produced predictions")
        out = preds[0].copy()
        out["forecast"] = np.mean([p["forecast"].values for p in preds], axis=0)
        return out
