"""
02_silver_pipeline.py
=====================
Reads raw bronze CSVs and produces cleaned, standardized silver-layer files:
  - Cleaned item IDs
  - Standardized dates
  - Removed duplicate transactions
  - Validated ranges (no negative stock/sales)
  - Joined dimension data embedded for downstream use

Output: data/silver/
"""

import os
import pandas as pd
import numpy as np

BRONZE_DIR = "data/bronze"
SILVER_DIR = "data/silver"
os.makedirs(SILVER_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# LOAD BRONZE
# ─────────────────────────────────────────────
print("[02] Loading bronze layer…")
sales_df     = pd.read_csv(f"{BRONZE_DIR}/sales_data.csv",      parse_dates=["date"])
inventory_df = pd.read_csv(f"{BRONZE_DIR}/inventory_log.csv",   parse_dates=["date"])
calendar_df  = pd.read_csv(f"{BRONZE_DIR}/calendar_table.csv",  parse_dates=["date"])
menu_df      = pd.read_csv(f"{BRONZE_DIR}/menu_item_master.csv")
property_df  = pd.read_csv(f"{BRONZE_DIR}/property.csv")

# ─────────────────────────────────────────────
# SILVER: CALENDAR  (no changes needed, pass through)
# ─────────────────────────────────────────────
calendar_df["date"] = pd.to_datetime(calendar_df["date"])
calendar_df = calendar_df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
calendar_df.to_csv(f"{SILVER_DIR}/calendar_table.csv", index=False)
print(f"[02] calendar_table.csv   → {len(calendar_df)} rows")

# ─────────────────────────────────────────────
# SILVER: PROPERTY  (validate, standardise)
# ─────────────────────────────────────────────
property_df["property_id"]    = property_df["property_id"].str.strip().str.upper()
property_df["location"]       = property_df["location"].str.strip().str.title()
property_df["seasonality_type"] = property_df["seasonality_type"].str.strip().str.lower()
property_df["avg_occupancy"]  = property_df["avg_occupancy"].clip(0, 1)
property_df = property_df.drop_duplicates(subset=["property_id"]).reset_index(drop=True)
property_df.to_csv(f"{SILVER_DIR}/property.csv", index=False)
print(f"[02] property.csv          → {len(property_df)} rows")

# ─────────────────────────────────────────────
# SILVER: MENU ITEM MASTER
# ─────────────────────────────────────────────
menu_df["item_id"]   = menu_df["item_id"].str.strip().str.upper()
menu_df["item_name"] = menu_df["item_name"].str.strip()
menu_df["category"]  = menu_df["category"].str.strip().str.lower()
# Validate numeric fields
menu_df["shelf_life_days"]         = menu_df["shelf_life_days"].clip(lower=1)
menu_df["unit_cost"]               = menu_df["unit_cost"].clip(lower=0)
menu_df["supplier_lead_time_days"] = menu_df["supplier_lead_time_days"].clip(lower=1)
menu_df = menu_df.drop_duplicates(subset=["item_id"]).reset_index(drop=True)
menu_df.to_csv(f"{SILVER_DIR}/menu_item_master.csv", index=False)
print(f"[02] menu_item_master.csv  → {len(menu_df)} rows")

# ─────────────────────────────────────────────
# SILVER: SALES DATA
# ─────────────────────────────────────────────
# 1. Standardise IDs
sales_df["property_id"] = sales_df["property_id"].str.strip().str.upper()
sales_df["item_id"]     = sales_df["item_id"].str.strip().str.upper()

# 2. Validate date
sales_df["date"] = pd.to_datetime(sales_df["date"], errors="coerce")
before = len(sales_df)
sales_df = sales_df.dropna(subset=["date"])
print(f"[02]   sales: dropped {before - len(sales_df)} rows with invalid dates")

# 3. Remove duplicates (same transaction_id)
before = len(sales_df)
sales_df = sales_df.drop_duplicates(subset=["transaction_id"])
print(f"[02]   sales: dropped {before - len(sales_df)} duplicate transaction_ids")

# 4. Clip negatives
sales_df["quantity_sold"] = sales_df["quantity_sold"].clip(lower=0)
sales_df["revenue"]       = sales_df["revenue"].clip(lower=0)

# 5. Validate FK: only keep rows whose item_id / property_id exist in master
valid_items = set(menu_df["item_id"])
valid_props = set(property_df["property_id"])
before = len(sales_df)
sales_df = sales_df[
    sales_df["item_id"].isin(valid_items) &
    sales_df["property_id"].isin(valid_props)
]
print(f"[02]   sales: dropped {before - len(sales_df)} rows with unknown FK")

sales_df = sales_df.sort_values(["property_id", "item_id", "date"]).reset_index(drop=True)
sales_df.to_csv(f"{SILVER_DIR}/sales_data.csv", index=False)
print(f"[02] sales_data.csv        → {len(sales_df):,} rows")

# ─────────────────────────────────────────────
# SILVER: INVENTORY LOG
# ─────────────────────────────────────────────
inventory_df["property_id"] = inventory_df["property_id"].str.strip().str.upper()
inventory_df["item_id"]     = inventory_df["item_id"].str.strip().str.upper()
inventory_df["date"]        = pd.to_datetime(inventory_df["date"], errors="coerce")

before = len(inventory_df)
inventory_df = inventory_df.dropna(subset=["date"])
print(f"[02]   inventory: dropped {before - len(inventory_df)} rows with invalid dates")

# Clip negatives
for col in ["opening_stock", "received_stock", "closing_stock", "wastage_quantity"]:
    inventory_df[col] = inventory_df[col].clip(lower=0)

# FK validation
before = len(inventory_df)
inventory_df = inventory_df[
    inventory_df["item_id"].isin(valid_items) &
    inventory_df["property_id"].isin(valid_props)
]
print(f"[02]   inventory: dropped {before - len(inventory_df)} rows with unknown FK")

# Remove duplicate (property, item, date) combos — keep last
before = len(inventory_df)
inventory_df = inventory_df.drop_duplicates(subset=["property_id", "item_id", "date"], keep="last")
print(f"[02]   inventory: dropped {before - len(inventory_df)} duplicate (prop, item, date) combos")

inventory_df = inventory_df.sort_values(["property_id", "item_id", "date"]).reset_index(drop=True)
inventory_df.to_csv(f"{SILVER_DIR}/inventory_log.csv", index=False)
print(f"[02] inventory_log.csv     → {len(inventory_df):,} rows")

# ─────────────────────────────────────────────
# SILVER: DATA QUALITY REPORT
# ─────────────────────────────────────────────
report = {
    "table":        ["calendar", "property", "menu_item_master", "sales_data", "inventory_log"],
    "row_count":    [len(calendar_df), len(property_df), len(menu_df), len(sales_df), len(inventory_df)],
    "null_counts":  [
        calendar_df.isnull().sum().sum(),
        property_df.isnull().sum().sum(),
        menu_df.isnull().sum().sum(),
        sales_df.isnull().sum().sum(),
        inventory_df.isnull().sum().sum(),
    ],
}
quality_df = pd.DataFrame(report)
quality_df.to_csv(f"{SILVER_DIR}/data_quality_report.csv", index=False)
print(f"\n[02] data_quality_report.csv saved.")
print(quality_df.to_string(index=False))
print(f"\n✅  Silver layer complete → {SILVER_DIR}/")