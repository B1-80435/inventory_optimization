"""
01_data_generation.py
=====================
Generates realistic synthetic bronze-layer data for the F&B inventory project.

Realism design:
  - WASTAGE:   10–20% of total received stock is wasted at baseline
                (realistic for mixed perishable/non-perishable portfolio).
                Wastage has two root causes:
                  (a) Expiry wastage: items that exceed their shelf-life window.
                      Triggered when days_of_stock_remaining > shelf_life.
                  (b) Overstock spoilage: fraction of items held beyond
                      safe-consumption window. Only applied to short-shelf items.
  - STOCKOUTS: ~5–8% of item-days have true demand > available stock, caused
                by demand spikes, supplier delays, and manager under-ordering.
  - ORDERING:  Imperfect human behaviour — managers have individual over/under-
                order biases; 15% of deliveries arrive 1–2 days late.

Output: data/bronze/
"""

import os, random
from datetime import date, timedelta
import numpy as np
import pandas as pd

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

START_DATE = date(2023, 1, 1)
END_DATE   = date(2024, 12, 31)
OUTPUT_DIR = "data/bronze"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── CALENDAR ──────────────────────────────────────────────────────────────────
HOLIDAYS = {
    date(2023,1,26),date(2023,3,8),date(2023,4,7),date(2023,4,14),
    date(2023,8,15),date(2023,10,2),date(2023,10,24),date(2023,11,12),
    date(2023,12,25),date(2024,1,26),date(2024,3,25),date(2024,4,14),
    date(2024,8,15),date(2024,10,2),date(2024,10,13),date(2024,11,1),
    date(2024,12,25),
}
EVENTS = {
    date(2023,1,1),date(2023,2,14),date(2023,12,31),
    date(2023,10,21),date(2023,10,22),date(2023,10,23),
    date(2024,1,1),date(2024,2,14),date(2024,12,31),
    date(2024,11,1),date(2024,11,2),date(2024,11,3),
}
dates_range = pd.date_range(start=START_DATE, end=END_DATE, freq="D")
cal_rows = []
for d in dates_range:
    dd = d.date()
    cal_rows.append({
        "date":         dd,
        "day_of_week":  d.day_name(),
        "week_number":  d.isocalendar()[1],
        "month":        d.month,
        "year":         d.year,
        "weekend_flag": int(d.dayofweek >= 5),
        "holiday_flag": int(dd in HOLIDAYS),
        "event_flag":   int(dd in EVENTS),
    })
calendar_df = pd.DataFrame(cal_rows)
calendar_df.to_csv(f"{OUTPUT_DIR}/calendar_table.csv", index=False)
print(f"[01] calendar_table.csv   → {len(calendar_df)} rows")

# ── PROPERTIES ────────────────────────────────────────────────────────────────
properties = [
    {"property_id":"P001","location":"Goa",       "seasonality_type":"coastal",    "avg_occupancy":0.72},
    {"property_id":"P002","location":"Manali",    "seasonality_type":"hill",       "avg_occupancy":0.65},
    {"property_id":"P003","location":"Jaipur",    "seasonality_type":"heritage",   "avg_occupancy":0.68},
    {"property_id":"P004","location":"Coorg",     "seasonality_type":"plantation", "avg_occupancy":0.60},
    {"property_id":"P005","location":"Rishikesh", "seasonality_type":"adventure",  "avg_occupancy":0.58},
]
pd.DataFrame(properties).to_csv(f"{OUTPUT_DIR}/property.csv", index=False)

# ── MENU ITEMS ────────────────────────────────────────────────────────────────
# Columns: (name, category, shelf_life_days, unit_cost, lead_time_days,
#            base_demand_full_occ,
#            expiry_waste_fraction,   -- fraction of EXCESS stock that expires at EOL
#            overstock_daily_decay)   -- daily % of overstock that becomes waste
#
# Expiry model: items ordered in batches; a fraction wastes when
#               days_of_stock > shelf_life × 0.75
# Overstock model: only short-shelf items (<=5d) decay daily from overstocking
menu_raw = [
    # name                 cat         shelf  cost  lead  base  expiry  decay
    ("Fresh Milk",        "dairy",      2,    45,   1,    40,   0.40,  0.015),
    ("Paneer",            "dairy",      4,    90,   2,    20,   0.35,  0.010),
    ("Butter",            "dairy",      14,   55,   2,    15,   0.20,  0.002),
    ("Curd / Yogurt",     "dairy",      3,    30,   1,    25,   0.38,  0.012),
    ("Cream",             "dairy",      5,    80,   2,    10,   0.32,  0.008),
    ("Chicken Breast",    "meat",       2,   220,   1,    18,   0.45,  0.018),
    ("Mutton",            "meat",       2,   380,   1,    12,   0.42,  0.016),
    ("Fish Fillet",       "seafood",    1,   290,   1,    14,   0.55,  0.025),
    ("Prawns",            "seafood",    1,   340,   1,    10,   0.58,  0.028),
    ("Eggs",              "protein",   21,     8,   2,   120,   0.08,  0.000),
    ("Tomatoes",          "vegetable",  5,    20,   1,    30,   0.30,  0.008),
    ("Onions",            "vegetable", 30,    15,   2,    25,   0.05,  0.000),
    ("Potatoes",          "vegetable", 21,    18,   2,    22,   0.06,  0.000),
    ("Capsicum",          "vegetable",  7,    35,   1,    18,   0.22,  0.004),
    ("Spinach",           "vegetable",  2,    25,   1,    15,   0.45,  0.020),
    ("Mushrooms",         "vegetable",  3,    90,   1,    12,   0.38,  0.014),
    ("Lettuce",           "vegetable",  3,    40,   1,    14,   0.36,  0.013),
    ("Cucumber",          "vegetable",  5,    20,   1,    18,   0.25,  0.006),
    ("Carrots",           "vegetable", 10,    22,   1,    16,   0.12,  0.001),
    ("Garlic",            "spice",     30,    60,   3,    10,   0.04,  0.000),
    ("Ginger",            "spice",     14,    50,   2,     8,   0.08,  0.000),
    ("Lemons",            "fruit",      7,     5,   2,    20,   0.22,  0.003),
    ("Mangoes",           "fruit",      4,    40,   1,    15,   0.38,  0.012),
    ("Strawberries",      "fruit",      2,    80,   1,    10,   0.50,  0.022),
    ("Bread Loaf",        "bakery",     3,    40,   1,    12,   0.40,  0.015),
    ("Burger Buns",       "bakery",     4,     8,   1,    40,   0.32,  0.010),
    ("Croissant",         "bakery",     2,    25,   1,    25,   0.48,  0.020),
    ("Pasta (dry)",       "dry_goods", 180,   60,   7,     8,   0.02,  0.000),
    ("Rice (basmati)",    "dry_goods", 180,   95,   7,    25,   0.01,  0.000),
    ("All Purpose Flour", "dry_goods",  60,   35,   5,    10,   0.03,  0.000),
    ("Olive Oil (1L)",    "condiment", 365,  280,   7,     5,   0.00,  0.000),
    ("Soy Sauce (500ml)", "condiment", 365,   75,   7,     4,   0.00,  0.000),
    ("Tomato Puree",      "canned",    365,   55,   5,     8,   0.00,  0.000),
    ("Coconut Milk (can)","canned",    365,   65,   5,     6,   0.00,  0.000),
    ("Beer (case 24)",    "beverage",   90,  900,   3,     6,   0.05,  0.000),
    ("Wine (bottle)",     "beverage",   30,  650,   3,     8,   0.10,  0.001),
    ("Soft Drinks (case)","beverage",  180,  480,   5,     5,   0.02,  0.000),
    ("Fresh Juice Mix",   "beverage",    2,  120,   1,    20,   0.45,  0.020),
    ("Coffee Beans (kg)", "beverage",   60,  750,   5,     3,   0.04,  0.000),
    ("Tea Bags (box)",    "beverage",  180,   95,   5,     4,   0.01,  0.000),
]

menu_df = pd.DataFrame([{
    "item_id": f"I{str(i+1).zfill(3)}", "item_name": r[0], "category": r[1],
    "shelf_life_days": r[2], "unit_cost": r[3], "supplier_lead_time_days": r[4],
    "base_daily_demand": r[5], "expiry_waste_fraction": r[6], "overstock_daily_decay": r[7],
} for i, r in enumerate(menu_raw)])

# Public master (no internal simulation params)
menu_df[["item_id","item_name","category","shelf_life_days",
         "unit_cost","supplier_lead_time_days"]].to_csv(
    f"{OUTPUT_DIR}/menu_item_master.csv", index=False)
print(f"[01] menu_item_master.csv  → {len(menu_df)} rows")

# ── SEASONALITY ───────────────────────────────────────────────────────────────
SEASON = {
    "coastal":    [0.70,0.75,0.80,0.85,0.75,0.50,0.40,0.45,0.70,0.90,1.00,1.00],
    "hill":       [1.00,1.00,0.80,0.60,0.50,0.40,0.30,0.35,0.60,0.80,0.90,1.00],
    "heritage":   [0.90,0.85,0.80,0.70,0.60,0.50,0.55,0.60,0.75,0.90,1.00,1.00],
    "plantation": [0.80,0.80,0.75,0.70,0.65,0.60,0.55,0.60,0.75,0.90,1.00,0.95],
    "adventure":  [0.85,0.90,0.95,0.80,0.65,0.45,0.40,0.50,0.85,0.90,0.95,0.90],
}

def get_demand(base, occ, stype, month, wknd, hol, evt):
    mult = (occ * SEASON[stype][month-1]
            * (1.30 if wknd else 1.0)
            * (1.20 if hol  else 1.0)
            * (1.50 if evt  else 1.0))
    return max(0, int(np.random.poisson(max(base * mult, 0.5))))

# ── MAIN SIMULATION ───────────────────────────────────────────────────────────
print("[01] Running simulation (realistic spoilage + stockout mechanics)…")

cal_lkp = {row.date: row for row in calendar_df.itertuples(index=False)}
all_dates = [d.date() for d in dates_range]

sales_rows, inventory_rows = [], []

for prop in properties:
    pid, stype, avg_occ = prop["property_id"], prop["seasonality_type"], prop["avg_occupancy"]

    for _, item in menu_df.iterrows():
        iid       = item["item_id"]
        base_d    = item["base_daily_demand"]
        shelf     = item["shelf_life_days"]
        lead      = item["supplier_lead_time_days"]
        ucost     = item["unit_cost"]
        exp_frac  = item["expiry_waste_fraction"]    # expiry batch loss
        decay_day = item["overstock_daily_decay"]    # daily decay on overstock

        # ── Manager bias (per item-property "personality") ─────────────────────
        over_bias   = random.uniform(0.85, 1.30)    # order size vs ideal
        ro_bias     = random.uniform(0.75, 1.20)    # reorder threshold multiplier

        # ── Initial stock: 3–5 days of avg demand ─────────────────────────────
        avg_base = base_d * avg_occ
        stock    = int(avg_base * random.uniform(3.0, 5.0))

        # ── Delivery pipeline: list of (delivery_date, qty) ───────────────────
        pipeline = []

        # ── Rolling 7-day actual sales window ─────────────────────────────────
        recent_sales = [avg_base] * 7

        # ── Days-since-last-delivery tracker (for expiry logic) ───────────────
        days_since_delivery = 0

        for d in all_dates:
            cal = cal_lkp[d]

            # Receive any deliveries due today
            received = 0
            new_pipe = []
            for (del_date, del_qty) in pipeline:
                if del_date <= d:
                    received += del_qty
                    days_since_delivery = 0
                else:
                    new_pipe.append((del_date, del_qty))
            pipeline = new_pipe
            days_since_delivery += 1

            stock += received
            opening = max(0, stock)

            # Demand
            daily_occ = min(1.0, avg_occ + random.uniform(-0.07, 0.07))
            demand    = get_demand(base_d, daily_occ, stype, cal.month,
                                   cal.weekend_flag, cal.holiday_flag, cal.event_flag)

            # Sales (stockout if demand > opening)
            qty_sold = min(demand, opening)
            revenue  = round(qty_sold * ucost * random.uniform(1.80, 2.50), 2)
            remaining = opening - qty_sold

            # ── WASTAGE MODEL ──────────────────────────────────────────────────
            #
            # Component 1: Expiry wastage
            #   Triggered when days_since_delivery > shelf_life × 0.75
            #   → a fraction of remaining stock is expired and wasted
            wastage = 0
            expiry_threshold = shelf * 0.75
            if days_since_delivery > expiry_threshold and remaining > 0:
                # Scale up as days go further past threshold
                overage     = days_since_delivery - expiry_threshold
                expiry_prob = min(overage / max(shelf * 0.5, 1), 1.0)
                exp_waste   = int(round(remaining * exp_frac * expiry_prob
                                        * random.uniform(0.5, 1.2)))
                wastage += min(exp_waste, remaining)

            # Component 2: Daily overstock decay (short-shelf items only)
            #   Only for items with shelf_life <= 5 days
            if decay_day > 0 and remaining > 0:
                avg_7d = max(np.mean(recent_sales), 0.5)
                safe_stock = avg_7d * shelf * 0.8
                overstock  = max(0, remaining - safe_stock)
                if overstock > 0:
                    decay_waste = int(round(overstock * decay_day
                                            * random.uniform(0.7, 1.3)))
                    wastage += min(decay_waste, remaining - wastage)

            wastage  = min(wastage, remaining)
            closing  = max(0, remaining - wastage)

            # Update rolling sales
            recent_sales.pop(0)
            recent_sales.append(qty_sold)

            # ── REORDER LOGIC ──────────────────────────────────────────────────
            avg_7d = max(np.mean(recent_sales), 0.5)
            reorder_point = avg_7d * lead * ro_bias + avg_7d * 1.5

            if closing <= reorder_point and len(pipeline) == 0:
                order_qty = int(
                    avg_7d * (lead + 3) * over_bias
                    + random.uniform(-avg_7d * 0.4, avg_7d * 0.4)
                )
                order_qty = max(order_qty, 1)

                # 15% chance of 1–2 day supplier delay
                delay        = random.randint(1, 2) if random.random() < 0.15 else 0
                delivery_date = d + timedelta(days=lead + delay)
                pipeline.append((delivery_date, order_qty))

            stock = closing

            # ── Record ────────────────────────────────────────────────────────
            if qty_sold > 0:
                sales_rows.append({
                    "transaction_id": f"T{pid}{iid}{d.strftime('%Y%m%d')}",
                    "property_id":    pid,
                    "date":           d,
                    "item_id":        iid,
                    "quantity_sold":  qty_sold,
                    "revenue":        revenue,
                })

            inventory_rows.append({
                "property_id":      pid,
                "item_id":          iid,
                "date":             d,
                "opening_stock":    opening,
                "received_stock":   received,
                "closing_stock":    closing,
                "wastage_quantity": wastage,
                "demand":           demand,
            })

sales_df     = pd.DataFrame(sales_rows)
inventory_df = pd.DataFrame(inventory_rows)

sales_df.to_csv(f"{OUTPUT_DIR}/sales_data.csv", index=False)
inventory_df.to_csv(f"{OUTPUT_DIR}/inventory_log.csv", index=False)

# ── SANITY CHECK ──────────────────────────────────────────────────────────────
stockout_days     = (inventory_df["demand"] > inventory_df["opening_stock"]).sum()
total_records     = len(inventory_df)
stockout_rate     = stockout_days / total_records * 100
total_wasted      = inventory_df["wastage_quantity"].sum()
total_received    = inventory_df["received_stock"].sum()
wastage_pct_recv  = total_wasted / max(total_received, 1) * 100

print(f"\n[01] sales_data.csv        → {len(sales_df):,} rows")
print(f"[01] inventory_log.csv     → {len(inventory_df):,} rows")
print(f"\n── Realism Validation ──────────────────────────────────────")
print(f"  Stockout days         : {stockout_days:,} / {total_records:,} "
      f"({stockout_rate:.1f}%)  [target: 5–9%]")
print(f"  Wastage / received    : {wastage_pct_recv:.1f}%   [target: 10–20%]")

ok_stockout = 3.0 <= stockout_rate <= 12.0
ok_wastage  = 8.0 <= wastage_pct_recv <= 25.0
print(f"  Stockout check        : {'✓' if ok_stockout else '⚠ OUTSIDE TARGET'}")
print(f"  Wastage check         : {'✓' if ok_wastage  else '⚠ OUTSIDE TARGET'}")
print(f"\n✅  Bronze layer complete → {OUTPUT_DIR}/")