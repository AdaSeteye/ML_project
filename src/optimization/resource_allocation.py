"""
Resource allocation optimization using linear programming (SciPy).
Maximize total value subject to resource constraints.
"""
import numpy as np
from scipy.optimize import linprog
from typing import List, Dict, Any, Optional


def optimize_resource_allocation(
    value_per_unit: List[float],
    resource_usage: np.ndarray,
    resource_limits: List[float],
    bounds_low: Optional[List[float]] = None,
    bounds_high: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Maximize sum(value_per_unit[i] * x[i]) subject to:
      resource_usage @ x <= resource_limits
      bounds_low <= x <= bounds_high (element-wise)

    Args:
        value_per_unit: value (e.g. profit) per unit of each activity
        resource_usage: matrix of shape (n_resources, n_activities)
        resource_limits: max amount of each resource
        bounds_low: lower bound per activity (default 0)
        bounds_high: upper bound per activity (default inf)

    Returns:
        dict with 'x' (solution), 'objective_value', 'success', 'message'
    """
    n_activities = len(value_per_unit)
    n_resources = len(resource_limits)
    resource_usage = np.atleast_2d(resource_usage)
    if resource_usage.shape[0] != n_resources:
        resource_usage = resource_usage.T
    assert resource_usage.shape == (n_resources, n_activities)

    # linprog minimizes c @ x => use -value for maximization
    c = -np.array(value_per_unit, dtype=float)
    A_ub = resource_usage
    b_ub = np.array(resource_limits, dtype=float)

    bounds_low = bounds_low if bounds_low is not None else [0.0] * n_activities
    bounds_high = bounds_high if bounds_high is not None else [np.inf] * n_activities
    bounds = [(l, u) for l, u in zip(bounds_low, bounds_high)]

    result = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

    return {
        "x": result.x.tolist() if result.x is not None else [],
        "objective_value": float(-result.fun) if result.success and result.fun is not None else None,
        "success": bool(result.success),
        "message": str(result.message) if result.message else "",
    }
