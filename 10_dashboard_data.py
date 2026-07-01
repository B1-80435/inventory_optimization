"""
10_dashboard_data.py
====================
Prepares lean, dashboard-ready CSVs for the Streamlit app.
Fewer, wider files rather than many narrow files.

3 tab outputs
─────────────
  TAB 1 — Executive:
    dashboard/exec_kpi_scorecard.csv       — headline KPI cards
    dashboard/exec_monthly_trend.csv       — combined monthly trend
    dashboard/exec_by_property.csv         — property scorecard

  TAB 2 — Operations:
    dashboard/ops_forecast_vs_actual.csv   — last 60d actual + 14d forecast
    dashboard/ops_order_table.csv          — order recommendations (all items)
    dashboard/ops_wastage_heatmap.csv      — item × month wastage grid

  TAB 3 — Inventory Health:
    dashboard/inv_health.csv               — per-item snapshot
    dashboard/inv_top_wastage.csv          — top 20 wastage items
    dashboard/inv_category_summary.csv     — category-level breakdown

Support:
    dashboard/model_performance.csv        — MAE/MAPE by model & item
"""

import os
import numpy as np
import pandas as pd

GOLD_DIR    = "data/gold"
PROC_DIR    = "procurement"
SIM_DIR     = "simulations"
REPORTS_DIR = "reports"
FORECAST_DIR = "forecasts"
DASH_DIR    = "dashboard"
os.makedirs(DASH_DIR, exist_ok=True)

print("[10] Loading all upstream data…")
gold        = pd.read_csv(f"{GOLD_DIR}/gold_daily.csv",            parse_dates=["date"])
reco        = pd.read_csv(f"{PROC_DIR}/procurement_recommendations.csv")
low_stock   = pd.read_csv(f"{PROC_DIR}/low_stock_alerts.csv")
wastage_sim = pd.read_csv(f"{SIM_DIR}/wastage_simulation.csv",     parse_dates=["date"])
wastage_mon = pd.read_csv(f"{SIM_DIR}/wastage_monthly_summary.csv")
stockout_mon= pd.read_csv(f"{SIM_DIR}/stockout_monthly_summary.csv")
kpi_monthly = pd.read_csv(f"{REPORTS_DIR}/kpi_monthly_trend.csv")
kpi_prop    = pd.read_csv(f"{REPORTS_DIR}/kpi_by_property.csv")
kpi_cards   = pd.read_csv(f"{REPORTS_DIR}/cost_impact_summary.csv")
annual      = pd.read_csv(f"{REPORTS_DIR}/annual_projection.csv")
model_eval  = pd.read_csv(f"{FORECAST_DIR}/model_evaluation.csv") if os.path.exists(f"{FORECAST_DIR}/model_evaluation.csv") else pd.DataFrame()
feat_imp    = pd.read_csv(f"{FORECAST_DIR}/feature_importance.csv") if os.path.exists(f"{FORECAST_DIR}/feature_importance.csv") else pd.DataFrame()
xgb_fc      = pd.read_csv(f"{FORECAST_DIR}/xgb_forecasts.csv",    parse_dates=["forecast_date"]) if os.path.exists(f"{FORECAST_DIR}/xgb_forecasts.csv") else pd.DataFrame()
cat_sum     = pd.read_csv(f"{SIM_DIR}/wastage_by_category.csv")

print("[10] Building dashboard files…\n")

# ═══════════════════════════════════════════════════════════════════════════
# TAB 1 — EXECUTIVE
# ═══════════════════════════════════════════════════════════════════════════

# 1a. KPI scorecard (add annual projections as extra rows)
kpi_cards_out = kpi_cards[["kpi","baseline","optimised","improvement","improvement_pct","unit"]].copy()
kpi_cards_out.to_csv(f"{DASH_DIR}/exec_kpi_scorecard.csv", index=False)
print(f"  exec_kpi_scorecard.csv        → {len(kpi_cards_out)} rows")

annual.to_csv(f"{DASH_DIR}/exec_annual_projection.csv", index=False)
print(f"  exec_annual_projection.csv    → {len(annual)} rows")

# 1b. Monthly trend: all KPIs in one wide table
kpi_monthly["period"] = (
    kpi_monthly["year"].astype(str) + "-" +
    kpi_monthly["month"].astype(str).str.zfill(2)
)

# Merge wastage and stockout monthly
monthly_trend = kpi_monthly.merge(
    wastage_mon.groupby(["year","month"])
    .agg(opt_wastage_cost=("opt_wastage_cost","sum"),
         wastage_savings=("wastage_cost_saved","sum"),
         wastage_reduction_pct=("wastage_reduction_pct","mean"))
    .reset_index(),
    on=["year","month"], how="left"
).merge(
    stockout_mon.groupby(["year","month"])
    .agg(opt_stockout_days=("opt_stockout_days","sum"),
         stockout_rev_protected=("revenue_protected","sum"))
    .reset_index(),
    on=["year","month"], how="left"
)
monthly_trend["total_monthly_savings"] = (
    monthly_trend["wastage_savings"].fillna(0) +
    monthly_trend["stockout_rev_protected"].fillna(0)
).round(0)
monthly_trend.to_csv(f"{DASH_DIR}/exec_monthly_trend.csv", index=False)
print(f"  exec_monthly_trend.csv        → {len(monthly_trend)} rows")

# 1c. Property scorecard
kpi_prop_out = kpi_prop[[
    "property_id","total_revenue","wastage_cost","procurement_cost",
    "stockout_days","wastage_pct","stockout_rate","food_cost_pct",
    "opt_wastage_cost","wastage_cost_saved","wastage_reduction_pct","revenue_protected"
]].copy()
kpi_prop_out.to_csv(f"{DASH_DIR}/exec_by_property.csv", index=False)
print(f"  exec_by_property.csv          → {len(kpi_prop_out)} rows")

# ═══════════════════════════════════════════════════════════════════════════
# TAB 2 — OPERATIONS
# ═══════════════════════════════════════════════════════════════════════════

# 2a. Forecast vs actual: last 60 days of gold + 14-day forecast
last_60 = (
    gold.sort_values("date")
    .groupby(["property_id","item_id"])
    .tail(60)
    [["property_id","item_id","item_name","category","date",
      "quantity_sold","avg_daily_sales","stockout_flag"]]
    .copy()
)
last_60.rename(columns={"quantity_sold":"value"}, inplace=True)
last_60["series_type"] = "actual"

if not xgb_fc.empty:
    fc_out = xgb_fc.rename(columns={"forecast_date":"date","forecasted_demand":"value"}).copy()
    item_meta = gold[["item_id","item_name","category"]].drop_duplicates()
    fc_out = fc_out.merge(item_meta, on="item_id", how="left")

    # ── Apply day-of-week scaling ──────────────────────────────────────────
    # XGBoost predicts flat values because rolling_mean dominates (78% importance).
    # We scale each day's forecast by the item+property's own historical DoW pattern
    # so the chart shows realistic weekly rhythm rather than a flat line.
    gold["dow"] = pd.to_datetime(gold["date"]).dt.dayofweek
    dow_factors = (
        gold.groupby(["property_id", "item_id", "dow"])["quantity_sold"]
        .mean()
        .reset_index()
    )
    # Normalise: factor = dow_mean / overall_mean → preserves the forecast level
    item_means = (
        gold.groupby(["property_id", "item_id"])["quantity_sold"]
        .mean().reset_index().rename(columns={"quantity_sold": "item_mean"})
    )
    dow_factors = dow_factors.merge(item_means, on=["property_id","item_id"])
    dow_factors["dow_scale"] = (
        dow_factors["quantity_sold"] / dow_factors["item_mean"]
    ).clip(0.5, 2.0)   # cap at ±2× to avoid extremes
    dow_factors = dow_factors[["property_id","item_id","dow","dow_scale"]]

    fc_out["dow"] = pd.to_datetime(fc_out["date"]).dt.dayofweek
    fc_out = fc_out.merge(dow_factors, on=["property_id","item_id","dow"], how="left")
    fc_out["dow_scale"] = fc_out["dow_scale"].fillna(1.0)
    fc_out["value"] = (fc_out["value"] * fc_out["dow_scale"]).round(1)
    fc_out.drop(columns=["dow","dow_scale"], inplace=True)
    # ──────────────────────────────────────────────────────────────────────

    fc_out["series_type"]    = "forecast"
    fc_out["stockout_flag"]  = 0
    fc_out["avg_daily_sales"]= np.nan
    ops_ts = pd.concat([last_60, fc_out[last_60.columns]], ignore_index=True)
else:
    ops_ts = last_60

ops_ts.to_csv(f"{DASH_DIR}/ops_forecast_vs_actual.csv", index=False)
print(f"  ops_forecast_vs_actual.csv    → {len(ops_ts):,} rows")

# 2b. Order recommendations table (already well-formed)
reco_out = reco[[
    "property_id","item_id","item_name","category",
    "procurement_date","expected_delivery_date",
    "supplier_lead_time_days","shelf_life_days",
    "current_stock","days_stock_remaining",
    "projected_demand_lead","safety_stock",
    "recommended_order_qty","estimated_order_cost",
    "stockout_risk","wastage_risk","order_urgency","unit_cost",
    "rolling_mean_7",
]].copy()
reco_out.to_csv(f"{DASH_DIR}/ops_order_table.csv", index=False)
print(f"  ops_order_table.csv           → {len(reco_out)} rows")

# 2c. Wastage heatmap: item × month (pivot-ready)
wastage_heat = (
    wastage_sim.groupby(["item_name","category","year","month"])
    .agg(
        baseline_wastage_cost=("baseline_wastage_cost","sum"),
        opt_wastage_cost=("opt_wastage_cost",          "sum"),
        wastage_cost_saved=("wastage_cost_saved",      "sum"),
    )
    .reset_index()
)
wastage_heat["period"] = (
    wastage_heat["year"].astype(str) + "-" +
    wastage_heat["month"].astype(str).str.zfill(2)
)
wastage_heat.to_csv(f"{DASH_DIR}/ops_wastage_heatmap.csv", index=False)
print(f"  ops_wastage_heatmap.csv       → {len(wastage_heat):,} rows")

# ═══════════════════════════════════════════════════════════════════════════
# TAB 3 — INVENTORY HEALTH
# ═══════════════════════════════════════════════════════════════════════════

# 3a. Per-item health snapshot (latest date per property-item)
latest = (
    gold.sort_values("date")
    .groupby(["property_id","item_id"])
    .tail(1)
    .copy()
)
# Merge reco
health = latest[[
    "property_id","item_id","item_name","category",
    "date","closing_stock","avg_daily_sales","shelf_life_days",
    "days_of_stock_remaining","inventory_turnover_rate","wastage_cost","unit_cost",
]].merge(
    reco_out[["property_id","item_id","recommended_order_qty",
              "order_urgency","stockout_risk","wastage_risk",
              "days_stock_remaining","estimated_order_cost"]],
    on=["property_id","item_id"], how="left"
)
# Stock status label
health["stock_status"] = pd.cut(
    health["days_of_stock_remaining"],
    bins=[-1, 0.5, 2, 5, np.inf],
    labels=["OUT","CRITICAL","LOW","OK"]
)
health.to_csv(f"{DASH_DIR}/inv_health.csv", index=False)
print(f"  inv_health.csv                → {len(health)} rows")

# 3b. Top 20 wastage items (all time, both properties combined)
top_wastage = (
    gold.groupby(["item_id","item_name","category"])
    .agg(
        total_wastage_cost=("wastage_cost",     "sum"),
        total_wastage_units=("wastage_quantity","sum"),
        avg_monthly_wastage_cost=("wastage_cost", lambda x: x.sum()/24),
    )
    .reset_index()
    .sort_values("total_wastage_cost", ascending=False)
    .head(20)
    .reset_index(drop=True)
)
top_wastage["rank"] = top_wastage.index + 1
# Merge optimised
opt_by_item = (
    wastage_sim.groupby("item_id")
    .agg(opt_wastage_cost=("opt_wastage_cost","sum"),
         wastage_cost_saved=("wastage_cost_saved","sum"))
    .reset_index()
)
top_wastage = top_wastage.merge(opt_by_item, on="item_id", how="left")
top_wastage["reduction_pct"] = (
    top_wastage["wastage_cost_saved"] /
    top_wastage["total_wastage_cost"].replace(0,np.nan) * 100
).fillna(0).round(1)
top_wastage.to_csv(f"{DASH_DIR}/inv_top_wastage.csv", index=False)
print(f"  inv_top_wastage.csv           → {len(top_wastage)} rows")

# 3c. Category summary
cat_out = cat_sum[[
    "category","baseline_wastage_cost","opt_wastage_cost",
    "wastage_cost_saved","reduction_pct","overstock_rate"
]].copy()
cat_out.to_csv(f"{DASH_DIR}/inv_category_summary.csv", index=False)
print(f"  inv_category_summary.csv      → {len(cat_out)} rows")

# Support: model performance
if not model_eval.empty:
    model_eval.to_csv(f"{DASH_DIR}/model_performance.csv", index=False)
    print(f"  model_performance.csv         → {len(model_eval)} rows")

if not feat_imp.empty:
    feat_imp.to_csv(f"{DASH_DIR}/feature_importance.csv", index=False)
    print(f"  feature_importance.csv        → {len(feat_imp)} rows")

print(f"\n✅  Dashboard data complete → {DASH_DIR}/")
files = [f for f in os.listdir(DASH_DIR) if f.endswith(".csv")]
for f in sorted(files):
    n = len(pd.read_csv(f"{DASH_DIR}/{f}"))
    print(f"    {f:<40}  {n:>6} rows")