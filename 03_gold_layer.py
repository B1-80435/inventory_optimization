"""
03_gold_pipeline.py
===================
Builds the gold-layer daily item-level table with all required fields
per the document specification:

    property_id | date | item_id | quantity_sold | avg_daily_sales
    opening_stock | closing_stock | wastage_quantity | stockout_flag

Also joins calendar flags and item metadata for downstream scripts.

Output: data/gold/gold_daily.csv
"""

import os
import pandas as pd
import numpy as np

SILVER_DIR = "data/silver"
GOLD_DIR   = "data/gold"
os.makedirs(GOLD_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# LOAD SILVER
# ─────────────────────────────────────────────
print("[03] Loading silver layer…")
sales_df     = pd.read_csv(f"{SILVER_DIR}/sales_data.csv",      parse_dates=["date"])
inventory_df = pd.read_csv(f"{SILVER_DIR}/inventory_log.csv",   parse_dates=["date"])
calendar_df  = pd.read_csv(f"{SILVER_DIR}/calendar_table.csv",  parse_dates=["date"])
menu_df      = pd.read_csv(f"{SILVER_DIR}/menu_item_master.csv")
property_df  = pd.read_csv(f"{SILVER_DIR}/property.csv")

# ─────────────────────────────────────────────
# STEP 1: Aggregate daily sales per (property, item, date)
# ─────────────────────────────────────────────
daily_sales = (
    sales_df
    .groupby(["property_id", "item_id", "date"], as_index=False)
    .agg(quantity_sold=("quantity_sold", "sum"),
         daily_revenue=("revenue", "sum"))
)

# ─────────────────────────────────────────────
# STEP 2: Build complete spine (all property × item × date combos)
#         so days with zero sales are represented
# ─────────────────────────────────────────────
print("[03] Building full spine (property × item × date)…")
all_dates      = calendar_df[["date"]].copy()
all_properties = property_df[["property_id"]].copy()
all_items      = menu_df[["item_id"]].copy()

all_properties["_key"] = 1
all_items["_key"]      = 1
all_dates["_key"]      = 1

spine = (
    all_properties
    .merge(all_items,  on="_key")
    .merge(all_dates,  on="_key")
    .drop(columns="_key")
)

# ─────────────────────────────────────────────
# STEP 3: Left-join sales + inventory onto spine
# ─────────────────────────────────────────────
gold = spine.merge(daily_sales, on=["property_id", "item_id", "date"], how="left")
gold["quantity_sold"]  = gold["quantity_sold"].fillna(0).astype(int)
gold["daily_revenue"]  = gold["daily_revenue"].fillna(0)

gold = gold.merge(
    inventory_df[["property_id", "item_id", "date",
                  "opening_stock", "received_stock",
                  "closing_stock", "wastage_quantity"]],
    on=["property_id", "item_id", "date"],
    how="left"
)
for col in ["opening_stock", "received_stock", "closing_stock", "wastage_quantity"]:
    gold[col] = gold[col].fillna(0).astype(int)

# ─────────────────────────────────────────────
# STEP 4: Compute avg_daily_sales (trailing 30-day rolling mean per group)
# ─────────────────────────────────────────────
print("[03] Computing avg_daily_sales (trailing 30d rolling mean)…")
gold = gold.sort_values(["property_id", "item_id", "date"]).reset_index(drop=True)

gold["avg_daily_sales"] = (
    gold.groupby(["property_id", "item_id"])["quantity_sold"]
    .transform(lambda s: s.rolling(30, min_periods=1).mean().round(2))
)

# ─────────────────────────────────────────────
# STEP 5: stockout_flag  (demand > available stock)
#         We use: if closing_stock == 0 AND quantity_sold was potentially limited
#         A stockout is flagged when opening_stock == 0 on a day with demand
# ─────────────────────────────────────────────
# stockout_flag: true demand (incl. lost sales) exceeded available opening stock
# inventory_log carries a "demand" column written by 01_data_generation.py
if "demand" in inventory_df.columns:
    demand_ref = inventory_df[["property_id","item_id","date","demand"]].rename(
        columns={"demand":"true_demand"}
    )
    gold = gold.merge(demand_ref, on=["property_id","item_id","date"], how="left")
    gold["stockout_flag"] = (gold["true_demand"] > gold["opening_stock"]).astype(int)
    gold.drop(columns=["true_demand"], inplace=True)
else:
    gold["stockout_flag"] = (
        (gold["opening_stock"] == 0) & (gold["avg_daily_sales"] > 0)
    ).astype(int)

# ─────────────────────────────────────────────
# STEP 6: Join calendar flags
# ─────────────────────────────────────────────
gold = gold.merge(
    calendar_df[["date", "day_of_week", "week_number", "month", "year",
                 "weekend_flag", "holiday_flag", "event_flag"]],
    on="date",
    how="left"
)

# ─────────────────────────────────────────────
# STEP 7: Join item metadata
# ─────────────────────────────────────────────
gold = gold.merge(
    menu_df[["item_id", "item_name", "category",
             "shelf_life_days", "unit_cost", "supplier_lead_time_days"]],
    on="item_id",
    how="left"
)

# ─────────────────────────────────────────────
# STEP 8: Join property metadata
# ─────────────────────────────────────────────
gold = gold.merge(
    property_df[["property_id", "location", "seasonality_type", "avg_occupancy"]],
    on="property_id",
    how="left"
)

# ─────────────────────────────────────────────
# STEP 9: Derived operational columns
# ─────────────────────────────────────────────
# inventory_turnover_rate: qty_sold / avg opening stock (proxy)
gold["inventory_turnover_rate"] = np.where(
    gold["opening_stock"] > 0,
    (gold["quantity_sold"] / gold["opening_stock"]).round(4),
    0.0
)

# days_until_expiry proxy: closing_stock / max(avg_daily_sales,1) capped by shelf_life
_days_raw = np.where(
    gold["avg_daily_sales"] > 0,
    (gold["closing_stock"] / gold["avg_daily_sales"]).round(1),
    0.0
)
gold["days_of_stock_remaining"] = np.minimum(_days_raw, gold["shelf_life_days"].values)

# wastage cost
gold["wastage_cost"] = (gold["wastage_quantity"] * gold["unit_cost"]).round(2)

# ─────────────────────────────────────────────
# FINAL COLUMN ORDER
# ─────────────────────────────────────────────
col_order = [
    "property_id", "location", "seasonality_type", "avg_occupancy",
    "date", "year", "month", "week_number", "day_of_week",
    "weekend_flag", "holiday_flag", "event_flag",
    "item_id", "item_name", "category",
    "shelf_life_days", "unit_cost", "supplier_lead_time_days",
    "quantity_sold", "daily_revenue", "avg_daily_sales",
    "opening_stock", "received_stock", "closing_stock",
    "wastage_quantity", "wastage_cost",
    "stockout_flag",
    "inventory_turnover_rate", "days_of_stock_remaining",
]
gold = gold[col_order]

gold = gold.sort_values(["property_id", "item_id", "date"]).reset_index(drop=True)
gold.to_csv(f"{GOLD_DIR}/gold_daily.csv", index=False)

print(f"[03] gold_daily.csv        → {len(gold):,} rows  ×  {gold.shape[1]} columns")
print(f"\nColumn list:\n{list(gold.columns)}")

# Quick summary stats
print("\n── Gold Layer Summary ──────────────────────────────────────")
print(f"  Date range    : {gold['date'].min().date()} → {gold['date'].max().date()}")
print(f"  Properties    : {gold['property_id'].nunique()}")
print(f"  Items         : {gold['item_id'].nunique()}")
print(f"  Total sales   : {gold['quantity_sold'].sum():,} units")
print(f"  Total revenue : ₹{gold['daily_revenue'].sum():,.0f}")
print(f"  Total wastage : {gold['wastage_quantity'].sum():,} units  (₹{gold['wastage_cost'].sum():,.0f})")
print(f"  Stockout days : {gold['stockout_flag'].sum():,}")
print(f"\n✅  Gold layer complete → {GOLD_DIR}/")