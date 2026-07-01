"""
04_feature_engineering.py
=========================
Builds the full ML feature matrix from the gold layer.

Features per the document:
  Time-based    : day_of_week_num, month, weekend_flag, holiday_flag
  Lag features  : sales_lag_1, sales_lag_7, sales_lag_14
  Rolling       : rolling_mean_7, rolling_mean_30, rolling_std_7
  Operational   : occupancy_rate (daily simulated), event_flag, temperature
  Shelf life    : days_until_expiry (proxy), inventory_turnover_rate

Output: data/features/feature_matrix.csv
"""

import os
import numpy as np
import pandas as pd

GOLD_DIR     = "data/gold"
FEATURES_DIR = "features"
os.makedirs(FEATURES_DIR, exist_ok=True)

print("[04] Loading gold layer...")
gold = pd.read_csv(f"{GOLD_DIR}/gold_daily.csv", parse_dates=["date"])
gold = gold.sort_values(["property_id", "item_id", "date"]).reset_index(drop=True)
print(f"[04] Gold shape: {gold.shape}")

# ── Simulated daily occupancy rate ───────────────────────
rng = np.random.default_rng(42)
gold["occupancy_rate"] = (
    gold["avg_occupancy"] + rng.uniform(-0.08, 0.08, len(gold))
).clip(0.0, 1.0).round(3)

# ── Temperature proxy ────────────────────────────────────
TEMP_BASE = {
    "coastal": 30, "hill": 12, "heritage": 28,
    "plantation": 24, "adventure": 20,
}
base_temps    = gold["seasonality_type"].map(TEMP_BASE).fillna(25)
seasonal_wave = 6 * np.sin(2 * np.pi * (gold["month"] - 4) / 12)
gold["temperature"] = (base_temps + seasonal_wave + rng.uniform(-1.5, 1.5, len(gold))).round(1)

# ── Time-based features ──────────────────────────────────
DOW_MAP = {"Monday":0,"Tuesday":1,"Wednesday":2,"Thursday":3,
           "Friday":4,"Saturday":5,"Sunday":6}
gold["day_of_week_num"] = gold["day_of_week"].map(DOW_MAP)
gold["quarter"]         = gold["date"].dt.quarter
gold["day_of_month"]    = gold["date"].dt.day

# ── Lag features (transform — pandas 3.x safe) ───────────
print("[04] Computing lag features...")
grp = gold.groupby(["property_id", "item_id"])["quantity_sold"]
for lag in (1, 7, 14):
    gold[f"sales_lag_{lag}"] = grp.transform(lambda s, l=lag: s.shift(l))

# ── Rolling features ──────────────────────────────────────
print("[04] Computing rolling features...")
grp = gold.groupby(["property_id", "item_id"])["quantity_sold"]
gold["rolling_mean_7"]  = grp.transform(lambda s: s.rolling(7,  min_periods=1).mean().round(3))
gold["rolling_mean_30"] = grp.transform(lambda s: s.rolling(30, min_periods=1).mean().round(3))
gold["rolling_std_7"]   = grp.transform(lambda s: s.rolling(7,  min_periods=1).std().fillna(0).round(3))

# ── Shelf life features ───────────────────────────────────
gold["days_until_expiry"] = np.minimum(
    (gold["closing_stock"] / gold["rolling_mean_7"].clip(lower=1)).round(1),
    gold["shelf_life_days"]
)

# ── Target columns ────────────────────────────────────────
print("[04] Computing target demand...")
grp2 = gold.groupby(["property_id", "item_id"])["quantity_sold"]
gold["target_demand_next1"] = grp2.transform(lambda s: s.shift(-1))
gold["target_demand_next7"] = grp2.transform(lambda s: s.rolling(7).mean().shift(-7).round(2))

# ── Drop burn-in rows ─────────────────────────────────────
before = len(gold)
lag_cols = ["sales_lag_1", "sales_lag_7", "sales_lag_14"]
gold = gold.dropna(subset=lag_cols).reset_index(drop=True)
print(f"[04]   Dropped {before - len(gold):,} burn-in rows (null lags)")

# ── Final feature matrix ──────────────────────────────────
FEATURE_COLS = [
    "property_id","item_id","item_name","category","date",
    "year","month","quarter","day_of_month",
    "day_of_week_num","weekend_flag","holiday_flag","event_flag",
    "occupancy_rate","temperature",
    "sales_lag_1","sales_lag_7","sales_lag_14",
    "rolling_mean_7","rolling_mean_30","rolling_std_7",
    "opening_stock","closing_stock","avg_daily_sales",
    "shelf_life_days","days_until_expiry",
    "inventory_turnover_rate","supplier_lead_time_days",
    "quantity_sold","target_demand_next1","target_demand_next7",
]

feature_df = gold[FEATURE_COLS].copy()
feature_df.to_csv(f"{FEATURES_DIR}/feature_matrix.csv", index=False)

print(f"[04] feature_matrix.csv   -> {len(feature_df):,} rows x {feature_df.shape[1]} columns")
print(f"\nNull % (key features):")
for col in ["sales_lag_1","sales_lag_7","sales_lag_14","rolling_mean_7","rolling_std_7"]:
    print(f"  {col:<30} null={feature_df[col].isnull().mean()*100:.1f}%")

print(f"\n[OK] Feature engineering complete -> {FEATURES_DIR}/")