"""
Run optimization examples: resource allocation and inventory (EOQ).
"""
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.optimization.resource_allocation import optimize_resource_allocation
from src.optimization.inventory_optimization import optimize_inventory

def main():
    print("=== Resource allocation ===")
    # Two activities: value 10 and 15 per unit. Two resources: limits 100, 80.
    # Usage: activity1 uses (2, 4), activity2 uses (3, 2)
    result = optimize_resource_allocation(
        value_per_unit=[10, 15],
        resource_usage=[[2, 3], [4, 2]],
        resource_limits=[100, 80],
    )
    print("Solution x:", result["x"])
    print("Objective (max value):", result["objective_value"])
    print("Success:", result["success"])

    print("\n=== Inventory (EOQ) ===")
    inv = optimize_inventory(
        annual_demand=3650,
        ordering_cost=100,
        holding_cost_per_unit_per_year=0.5,
        lead_time_days=7,
        demand_std_daily=5,
        service_level=0.95,
    )
    for k, v in inv.items():
        print(f"  {k}: {v}")

if __name__ == "__main__":
    main()
