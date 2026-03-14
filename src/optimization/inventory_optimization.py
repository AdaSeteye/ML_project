"""
Economic Order Quantity (EOQ) and reorder point optimization.
Combines holding cost, ordering cost, and service level (demand uncertainty).
"""
import math
import numpy as np
from typing import Dict, Any, Optional


def optimize_inventory(
    annual_demand: float,
    ordering_cost: float = 100.0,
    holding_cost_per_unit_per_year: float = 0.5,
    lead_time_days: float = 7.0,
    days_per_year: float = 365.0,
    demand_std_daily: Optional[float] = None,
    service_level: float = 0.95,
) -> Dict[str, Any]:
    """
    Compute EOQ and reorder point. If demand_std_daily is given, use it for
    safety stock (normal approximation).

    Returns:
        dict with order_quantity (EOQ), reorder_point, safety_stock, total_cost, etc.
    """
    # EOQ
    q_star = math.sqrt(2 * annual_demand * ordering_cost / holding_cost_per_unit_per_year)
    q_star = max(1, round(q_star))

    # Average demand during lead time
    daily_demand = annual_demand / days_per_year
    demand_during_lead_time = daily_demand * lead_time_days

    # Safety stock (if we have demand uncertainty and service level)
    safety_stock = 0.0
    if demand_std_daily is not None and demand_std_daily > 0:
        # Std of demand over lead time
        sigma_lt = demand_std_daily * math.sqrt(lead_time_days)
        # Z for service level (e.g. 0.95 -> ~1.65)
        from scipy import stats
        z = float(stats.norm.ppf(service_level))
        safety_stock = z * sigma_lt

    reorder_point = demand_during_lead_time + safety_stock

    # Total cost (annual): ordering + holding
    n_orders = annual_demand / q_star
    total_ordering_cost = n_orders * ordering_cost
    avg_inventory = q_star / 2 + safety_stock
    total_holding_cost = avg_inventory * holding_cost_per_unit_per_year
    total_cost = total_ordering_cost + total_holding_cost

    return {
        "order_quantity": int(q_star),
        "reorder_point": round(reorder_point, 2),
        "safety_stock": round(safety_stock, 2),
        "demand_during_lead_time": round(demand_during_lead_time, 2),
        "total_annual_cost": round(total_cost, 2),
        "n_orders_per_year": round(n_orders, 2),
    }
