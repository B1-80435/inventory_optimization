# 🍽️ Predictive Inventory Optimisation — F&B Resort Portfolio

> End-to-end ML pipeline for reducing food wastage and preventing stockouts across a multi-property resort group. Simulates 2 years of realistic F&B operations, trains SARIMA + XGBoost demand forecasting models, and delivers actionable procurement recommendations through a Streamlit dashboard.

---

## 📊 Key Results

| Metric | Baseline | Optimised | Improvement |
|--------|----------|-----------|-------------|
| Food Wastage Cost | ₹27.9M | ₹17.4M | **↓ 37.7%** |
| Wastage % of Procurement | 21.3% | 14.3% | ↓ 7.0 pp |
| Procurement Cost | ₹130.8M | ₹121.8M | ↓ 6.8% |
| Food Cost % of Revenue | 59.1% | 53.8% | ↓ 8.9 pp |
| Revenue Lost to Stockouts | ₹7.2M | ₹2.2M | **↓ 70.1%** |
| **Total Annual Benefit** | — | — | **₹12.25M / yr** |

*2-year simulation across 5 properties × 40 menu items*

---

## 🗂️ Project Structure

```
Inventory_Optimization/
│
├── 01_data_generation.py       # Bronze layer — synthetic F&B data
├── 02_silver_pipeline.py       # Data cleaning & validation
├── 03_gold_layer.py            # Feature-rich daily spine
├── 04_feature_engineering.py   # ML feature matrix (lags, rolling stats)
├── 05_demand_forecasting.py    # SARIMA + XGBoost models + CV
├── 06_procurement_engine.py    # Order recommendations & alerts
├── 07_wastage_simulation.py    # Wastage reduction simulation
├── 08_stockout_simulation.py   # Stockout prevention simulation
├── 09_kpi_reporting.py         # Cost impact KPI report
├── 10_dashboard_data.py        # Dashboard-ready CSV exports
├── 11_dashboard.py             # Streamlit dashboard (3 tabs)
│
├── requirements.txt
│
└── data/
    ├── bronze/                 # Raw synthetic CSVs
    ├── silver/                 # Cleaned & validated
    ├── gold/                   # Enriched daily item table
    ├── features/               # ML feature matrix
    ├── forecasts/              # Forecast outputs + model artefacts
    ├── models/                 # Serialised XGBoost model (.pkl)
    ├── procurement/            # Order recommendations & alerts
    ├── simulations/            # Wastage & stockout simulation outputs
    ├── reports/                # KPI cost impact reports
    └── dashboard/              # Dashboard-ready CSVs
```

---

## ⚡ Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/your-org/inventory-optimization.git
cd inventory-optimization
pip install -r requirements.txt
```

> **Python 3.10+ required.** Tested on Python 3.13.
> System-managed environment: `pip install -r requirements.txt --break-system-packages`

### 2. Run the Full Pipeline

Execute scripts in order — each script depends on the output of the previous one.

```bash
python 01_data_generation.py
python 02_silver_pipeline.py
python 03_gold_layer.py
python 04_feature_engineering.py
python 05_demand_forecasting.py    # ~10–20 min (SARIMA + XGBoost grid search)
python 06_procurement_engine.py
python 07_wastage_simulation.py
python 08_stockout_simulation.py
python 09_kpi_reporting.py
python 10_dashboard_data.py
```

### 3. Launch the Dashboard

```bash
python -m streamlit run 11_dashboard.py
```

Open your browser at **http://localhost:8501**

---

## 🧪 Realism Validation Targets

| Metric | Target | Achieved |
|--------|--------|----------|
| Stockout rate | 5–9% of item-days | 3.9% |
| Wastage % of received stock | 10–20% | 13.8% |
| XGBoost MAPE | < 10% | 3.1% |
| Wastage reduction | 25–40% | 37.7% |

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Data generation | Python, NumPy, pandas |
| Time-series forecasting | statsmodels (SARIMA), XGBoost |
| Model evaluation | scikit-learn (TimeSeriesSplit) |
| Dashboard | Streamlit, Plotly |

---

## 📄 License

MIT License