"""
FastAPI application for forecasting and optimization endpoints.
"""
import os
from contextlib import asynccontextmanager
from typing import List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Project root (parent of src)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Global model and data cache
_forecast_model = None
_forecast_data = None


def _load_data():
    global _forecast_data
    if _forecast_data is not None:
        return _forecast_data
    path = os.path.join(ROOT, "data", "demand_data.csv")
    if not os.path.isfile(path):
        return None
    _forecast_data = pd.read_csv(path)
    return _forecast_data


def _get_model():
    global _forecast_model
    if _forecast_model is not None:
        return _forecast_model
    from ..forecasting.train import train_forecasting_pipeline
    df = _load_data()
    if df is None or len(df) < 60:
        return None
    result = train_forecasting_pipeline(df, horizon=30, model_type="ensemble")
    _forecast_model = result["model"]
    return _forecast_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: optionally preload data
    _load_data()
    yield
    # Shutdown
    pass


app = FastAPI(title="AI Decision Systems API", version="1.0", lifespan=lifespan)


# --- Request/Response schemas ---

class ForecastRequest(BaseModel):
    horizon_days: Optional[int] = 30


class ResourceAllocationRequest(BaseModel):
    value_per_unit: List[float]
    resource_usage: List[List[float]]
    resource_limits: List[float]
    bounds_low: Optional[List[float]] = None
    bounds_high: Optional[List[float]] = None


class InventoryOptimizationRequest(BaseModel):
    annual_demand: float
    ordering_cost: Optional[float] = 100.0
    holding_cost_per_unit_per_year: Optional[float] = 0.5
    lead_time_days: Optional[float] = 7.0
    demand_std_daily: Optional[float] = None
    service_level: Optional[float] = 0.95


# --- Endpoints ---

@app.get("/health")
def health():
    return {"status": "ok", "service": "ai-decision-systems"}


@app.post("/forecast")
def forecast(req: ForecastRequest):
    """Return time series forecast for the next horizon_days."""
    model = _get_model()
    if model is None:
        raise HTTPException(status_code=503, detail="Data not available or too small. Run generate_data.py first.")
    horizon = req.horizon_days or 30
    horizon = min(90, max(1, horizon))
    pred = model.predict(periods=horizon)
    pred["date"] = pred["date"].astype(str)
    return {"forecast": pred.to_dict(orient="records"), "horizon_days": horizon}


@app.post("/optimize/resources")
def optimize_resources(req: ResourceAllocationRequest):
    """Solve resource allocation problem (maximize value subject to constraints)."""
    import numpy as np
    from ..optimization.resource_allocation import optimize_resource_allocation
    try:
        result = optimize_resource_allocation(
            value_per_unit=req.value_per_unit,
            resource_usage=np.array(req.resource_usage),
            resource_limits=req.resource_limits,
            bounds_low=req.bounds_low,
            bounds_high=req.bounds_high,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/optimize/inventory")
def optimize_inventory_endpoint(req: InventoryOptimizationRequest):
    """Compute EOQ and reorder point."""
    from ..optimization.inventory_optimization import optimize_inventory
    try:
        result = optimize_inventory(
            annual_demand=req.annual_demand,
            ordering_cost=req.ordering_cost or 100.0,
            holding_cost_per_unit_per_year=req.holding_cost_per_unit_per_year or 0.5,
            lead_time_days=req.lead_time_days or 7.0,
            demand_std_daily=req.demand_std_daily,
            service_level=req.service_level or 0.95,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
