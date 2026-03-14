"""
Streamlit dashboard for AI Decision Systems: forecasting and optimization.
"""
import os
import sys
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

st.set_page_config(page_title="AI Decision Systems", page_icon="📊", layout="wide")
st.title("AI Decision Systems: Forecasting & Optimization")

sidebar = st.sidebar
sidebar.header("Navigation")
page = sidebar.radio("Go to", ["Forecasting", "Optimization", "Data Analysis"])

data_path = os.path.join(ROOT, "data", "demand_data.csv")
df = None
if os.path.isfile(data_path):
    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])

# --- Forecasting ---
if page == "Forecasting":
    st.header("Time Series Forecasting")
    if df is not None and len(df) >= 60:
        horizon = st.slider("Forecast horizon (days)", 7, 90, 30)
        if st.button("Run forecast"):
            from src.forecasting.train import train_forecasting_pipeline
            with st.spinner("Training model and generating forecast..."):
                result = train_forecasting_pipeline(df, horizon=horizon, model_type="ensemble")
                forecast_df = result["forecast"]
            st.success(f"Model: {result['model_type']} | Train size: {result['train_size']}")
            st.line_chart(forecast_df.set_index("date")["forecast"])
            st.dataframe(forecast_df.head(14), use_container_width=True)
    else:
        st.warning("No data or too few rows. Run `python scripts/generate_data.py` first.")

# --- Optimization ---
if page == "Optimization":
    st.header("Optimization")
    opt_type = st.selectbox("Problem type", ["Resource allocation", "Inventory (EOQ)"])

    if opt_type == "Resource allocation":
        st.subheader("Maximize value subject to resource limits")
        st.markdown("Enter value per unit, resource usage matrix, and resource limits.")
        n_activities = st.number_input("Number of activities", min_value=1, max_value=10, value=2)
        value_str = st.text_input("Value per unit (comma-separated)", "10, 15")
        limits_str = st.text_input("Resource limits (comma-separated)", "100, 80")
        usage_str = st.text_input("Resource usage matrix (rows = resources; comma-separated values per row)", "2, 3\n4, 2")
        if st.button("Solve"):
            try:
                value_per_unit = [float(x) for x in value_str.split(",")]
                resource_limits = [float(x) for x in limits_str.split(",")]
                rows = [r.strip() for r in usage_str.strip().split("\n")]
                resource_usage = [[float(x) for x in row.split(",")] for row in rows]
                from src.optimization.resource_allocation import optimize_resource_allocation
                import numpy as np
                result = optimize_resource_allocation(
                    value_per_unit=value_per_unit,
                    resource_usage=np.array(resource_usage),
                    resource_limits=resource_limits,
                )
                st.json(result)
            except Exception as e:
                st.error(str(e))

    if opt_type == "Inventory (EOQ)":
        st.subheader("Economic Order Quantity & Reorder Point")
        annual_demand = st.number_input("Annual demand", min_value=1.0, value=3650.0)
        ordering_cost = st.number_input("Ordering cost", min_value=0.01, value=100.0)
        holding_cost = st.number_input("Holding cost per unit per year", min_value=0.01, value=0.5)
        lead_time = st.number_input("Lead time (days)", min_value=0.0, value=7.0)
        demand_std = st.number_input("Daily demand std (optional, for safety stock)", min_value=0.0, value=0.0)
        service_level = st.slider("Service level", 0.8, 0.99, 0.95)
        if st.button("Compute EOQ"):
            from src.optimization.inventory_optimization import optimize_inventory
            result = optimize_inventory(
                annual_demand=annual_demand,
                ordering_cost=ordering_cost,
                holding_cost_per_unit_per_year=holding_cost,
                lead_time_days=lead_time,
                demand_std_daily=demand_std if demand_std > 0 else None,
                service_level=service_level,
            )
            st.json(result)

# --- Data Analysis ---
if page == "Data Analysis":
    st.header("Data Analysis")
    if df is not None:
        from src.analysis.eda import run_eda_summary
        summary = run_eda_summary(df)
        st.subheader("Summary statistics")
        st.json({k: v for k, v in summary.items() if k not in ("by_day_of_week",)})
        if "by_day_of_week" in summary:
            st.write("By day of week", summary["by_day_of_week"])
        st.subheader("Demand over time")
        st.line_chart(df.set_index("date")["demand"])
        st.dataframe(df.tail(100), use_container_width=True)
    else:
        st.warning("No data. Run `python scripts/generate_data.py` first.")
