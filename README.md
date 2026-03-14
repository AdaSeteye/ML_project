# AI Decision Systems: Forecasting & Optimization

A sample project demonstrating **AI-driven decision systems** with focus on **forecasting** and **optimization**, showcasing machine learning algorithms, data analysis, and model deployment.

## Overview

This project implements:

1. **Forecasting** – Time series and ML-based demand/sales forecasting with multiple models (Prophet, ARIMA, XGBoost, ensemble).
2. **Optimization** – Resource allocation and inventory optimization using linear programming and gradient-based methods.
3. **Data Analysis** – Exploratory data analysis (EDA), feature engineering, and pipeline utilities.
4. **Model Deployment** – REST API (FastAPI) and interactive dashboard (Streamlit) for inference and visualization.

## Project Structure

```
ai_decision_systems/
├── README.md
├── requirements.txt
├── config/
│   └── settings.yaml
├── data/
│   └── sample_data.csv          # Generated sample dataset
├── src/
│   ├── __init__.py
│   ├── analysis/                # Data analysis & EDA
│   │   ├── __init__.py
│   │   ├── eda.py
│   │   └── preprocessing.py
│   ├── forecasting/             # Forecasting models
│   │   ├── __init__.py
│   │   ├── models.py
│   │   ├── train.py
│   │   └── evaluate.py
│   ├── optimization/            # Optimization solvers
│   │   ├── __init__.py
│   │   ├── resource_allocation.py
│   │   └── inventory_optimization.py
│   └── api/                     # Deployment
│       ├── __init__.py
│       └── main.py
├── notebooks/
│   └── 01_eda_and_forecasting.ipynb
├── scripts/
│   ├── generate_data.py
│   ├── run_forecasting.py
│   └── run_optimization.py
└── app.py                       # Streamlit dashboard
```

## Setup

```bash
cd ai_decision_systems
python -m venv venv
venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

## Quick Start

### 1. Generate sample data

```bash
python scripts/generate_data.py
```

### 2. Run forecasting pipeline

```bash
python scripts/run_forecasting.py
```

### 3. Run optimization examples

```bash
python scripts/run_optimization.py
```

### 4. Start the API server

```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

### 5. Launch the dashboard

```bash
streamlit run app.py
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/forecast` | Get time series forecast (JSON: dates, horizon) |
| POST | `/optimize/resources` | Resource allocation optimization |
| POST | `/optimize/inventory` | Inventory optimization |

## Technologies

- **ML / Forecasting**: pandas, scikit-learn, statsmodels, xgboost, prophet (optional)
- **Optimization**: scipy, PuLP (optional)
- **API**: FastAPI, uvicorn
- **Dashboard**: Streamlit
- **Config**: PyYAML

## License

MIT (sample project for demonstration).
