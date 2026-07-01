"""
dashboard.py
============
F&B Inventory Optimisation — Streamlit Dashboard
Phase 9 visuals only. Clean, actionable, uncluttered.

Run:
    python -m streamlit run dashboard.py

Tabs:
    1. Executive View  — 4 KPI cards + 4 trend charts
    2. Operations View — Forecast vs actual | Order table | Low stock | Wastage heatmap
    3. Inventory Health — Turnover ratio | Days of stock remaining | Top wastage items
"""

import os
import warnings
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="F&B Inventory Optimisation",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Paths anchored to script location — works from any terminal directory
_HERE    = os.path.dirname(os.path.abspath(__file__))
DASH_DIR = os.path.join(_HERE, "dashboard")
PROC_DIR = os.path.join(_HERE, "procurement")

# ── COLOURS ───────────────────────────────────────────────────────────────────
C_RED    = "#E05C5C"
C_GREEN  = "#4CAF82"
C_BLUE   = "#5B8DB8"
C_AMBER  = "#F5A623"
C_BG     = "#F7F9FC"

# ── DATA LOADING ──────────────────────────────────────────────────────────────
@st.cache_data
def load(fname, **kw):
    p = os.path.join(DASH_DIR, fname)
    return pd.read_csv(p, **kw) if os.path.exists(p) else pd.DataFrame()

@st.cache_data
def load_proc(fname, **kw):
    p = os.path.join(PROC_DIR, fname)
    return pd.read_csv(p, **kw) if os.path.exists(p) else pd.DataFrame()

kpi_cards  = load("exec_kpi_scorecard.csv")
annual     = load("exec_annual_projection.csv")
monthly    = load("exec_monthly_trend.csv")
prop_kpi   = load("exec_by_property.csv")
fc_df      = load("ops_forecast_vs_actual.csv", parse_dates=["date"])
order_tbl  = load("ops_order_table.csv")
heatmap_df = load("ops_wastage_heatmap.csv")
inv_health = load("inv_health.csv")
top_waste  = load("inv_top_wastage.csv")
cat_sum    = load("inv_category_summary.csv")
low_stock  = load_proc("low_stock_alerts.csv")

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🍽️ F&B Inventory")
    st.markdown("**Optimisation Dashboard**")
    st.divider()

    props = ["All Properties"]
    if not prop_kpi.empty:
        props += prop_kpi["property_id"].tolist()
    sel_prop = st.selectbox("🏨 Property", props)

    cats = ["All Categories"]
    if not cat_sum.empty:
        present = cat_sum[cat_sum["baseline_wastage_cost"] > 0]["category"].tolist()
        cats += sorted(present)
    sel_cat = st.selectbox("🍽️ Category", cats)

    st.divider()
    st.caption("📅 Jan 2023 – Dec 2024  (2-year portfolio)")
    st.caption("🔮 Forecast horizon: 14 days")
    st.caption("🏨 5 properties · 40 items")

    if not low_stock.empty:
        st.divider()
        st.error(f"🚨 **{len(low_stock)} items** need restocking now")

def fp(df, col="property_id"):
    return df if (sel_prop == "All Properties" or col not in df.columns) \
        else df[df[col] == sel_prop]

def fc(df, col="category"):
    return df if (sel_cat == "All Categories" or col not in df.columns) \
        else df[df[col] == sel_cat]


# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — EXECUTIVE VIEW
# ════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs([
    "📊 Executive View",
    "⚙️ Operations View",
    "🏪 Inventory Health",
])

with tab1:
    st.header("Executive Overview")
    st.caption(
        "Portfolio-level results across 5 properties · 40 items · 2 years (2023–2024) · "
        "All ₹ values are 2-year totals unless noted as annual."
    )

    # ── 4 KPI CARDS ──────────────────────────────────────────────────────────
    # Show only the 4 meaningful positive-improvement KPIs
    SHOW_KPIS = [
        "Food Wastage Cost (₹)",
        "Food Wastage % of Procurement",
        "Procurement Cost (₹)",
        "Food Cost as % of Revenue",
    ]
    if not kpi_cards.empty:
        kpi_show = kpi_cards[kpi_cards["kpi"].isin(SHOW_KPIS)].set_index("kpi").loc[SHOW_KPIS]
        c1, c2, c3, c4 = st.columns(4)
        for col, (kpi_name, row) in zip([c1,c2,c3,c4], kpi_show.iterrows()):
            if row["unit"] == "₹":
                val_str = f"₹{row['baseline']/1e6:.1f}M  (2-yr total)"
                imp_str = f"↓ ₹{row['improvement']/1e6:.1f}M saved"
            else:
                val_str = f"{row['baseline']:.1f}%"
                imp_str = f"↓ {abs(row['improvement']):.1f}pp reduction"
            with col:
                st.metric(
                    label=kpi_name,
                    value=val_str,
                    delta=f"{imp_str}  ({row['improvement_pct']:.1f}% better)",
                    delta_color="normal",
                )

    # ── ANNUAL PROJECTIONS ────────────────────────────────────────────────────
    if not annual.empty:
        st.divider()
        st.subheader("💰 Projected Annual Savings")
        PROJ_KPIS = [
            ("Annual Wastage Cost Savings (₹)", "Wastage Savings"),
            ("Annual Procurement Cost Savings (₹)", "Procurement Savings"),
            ("Annual Revenue Protected from Stockouts (₹)", "Revenue Protected"),
            ("Total Annual Benefit (₹)", "Total Benefit"),
        ]
        a1, a2, a3, a4 = st.columns(4)
        for col, (metric_key, label) in zip([a1,a2,a3,a4], PROJ_KPIS):
            row = annual[annual["metric"] == metric_key]
            v = float(row["value"].values[0]) if len(row) > 0 else 0
            with col:
                st.metric(label, f"₹{v/1e6:.2f}M / yr")

    st.divider()

    # ── 4 TREND CHARTS (Phase 9: wastage, procurement, stockout, savings) ─────
    if not monthly.empty:
        monthly["period"] = (monthly["year"].astype(str) + "-" +
                             monthly["month"].astype(str).str.zfill(2))

        # Aggregate across properties (monthly already portfolio-level)
        # monthly has opt_wastage_cost_x due to upstream merge — use whichever exists
        opt_col = "opt_wastage_cost_x" if "opt_wastage_cost_x" in monthly.columns else "opt_wastage_cost"
        agg = monthly.groupby("period", sort=True).agg(
            wastage_cost=("wastage_cost","sum"),
            opt_wastage_cost=(opt_col,"sum"),
            procurement_cost=("procurement_cost","sum"),
            stockout_days=("stockout_days","sum"),
            total_records=("total_records","sum"),
            wastage_savings=("wastage_savings","sum"),
            stockout_rev_protected=("stockout_rev_protected","sum"),
        ).reset_index()
        agg["stockout_rate_pct"] = (agg["stockout_days"] / agg["total_records"] * 100).round(2)
        agg["total_savings"] = agg["wastage_savings"].fillna(0) + agg["stockout_rev_protected"].fillna(0)

        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("**Food Wastage Cost Trend**")
            st.caption("Baseline vs what optimised ordering would have cost each month")
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=agg["period"], y=agg["wastage_cost"],
                name="Baseline", marker_color=C_RED, opacity=0.75,
            ))
            fig.add_trace(go.Bar(
                x=agg["period"], y=agg["opt_wastage_cost"],
                name="Optimised", marker_color=C_GREEN,
            ))
            fig.update_layout(
                barmode="group", height=300,
                xaxis_tickangle=-45, legend_orientation="h",
                margin=dict(t=10, b=60, l=10, r=10),
                plot_bgcolor=C_BG, paper_bgcolor="rgba(0,0,0,0)",
                yaxis_title="₹",
                font=dict(color="#cccccc"),
                xaxis=dict(gridcolor="#333"), yaxis=dict(gridcolor="#333"),
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            st.markdown("**Procurement Cost Trend**")
            st.caption("Monthly total procurement spend across all properties")
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=agg["period"], y=agg["procurement_cost"],
                mode="lines+markers", name="Procurement Cost",
                line=dict(color=C_BLUE, width=2),
                marker=dict(size=4),
            ))
            fig2.update_layout(
                height=300, xaxis_tickangle=-45,
                margin=dict(t=10, b=60, l=10, r=10),
                plot_bgcolor=C_BG, paper_bgcolor="rgba(0,0,0,0)",
                yaxis_title="₹",
                font=dict(color="#cccccc"),
                xaxis=dict(gridcolor="#333"), yaxis=dict(gridcolor="#333"),
            )
            st.plotly_chart(fig2, use_container_width=True)

        col_c, col_d = st.columns(2)

        with col_c:
            st.markdown("**Stockout Rate Trend**")
            st.caption(
                "% of (property × item) combinations that had a stockout each month. "
                "5,676 total stockout item-days = 3.9% rate across portfolio."
            )
            fig3 = go.Figure()
            fig3.add_trace(go.Bar(
                x=agg["period"], y=agg["stockout_rate_pct"],
                marker_color=C_AMBER, name="Stockout Rate %",
            ))
            fig3.update_layout(
                height=300, xaxis_tickangle=-45,
                margin=dict(t=10, b=60, l=10, r=10),
                plot_bgcolor=C_BG, paper_bgcolor="rgba(0,0,0,0)",
                yaxis_title="Stockout Rate %",
                font=dict(color="#cccccc"),
                xaxis=dict(gridcolor="#333"), yaxis=dict(gridcolor="#333"),
            )
            st.plotly_chart(fig3, use_container_width=True)

        with col_d:
            st.markdown("**Monthly Savings (Wastage Reduction + Revenue Protected)**")
            st.caption("Combined monthly benefit of optimised ordering")
            fig4 = go.Figure()
            fig4.add_trace(go.Scatter(
                x=agg["period"], y=agg["total_savings"],
                fill="tozeroy", mode="lines",
                line=dict(color=C_GREEN, width=2),
                fillcolor="rgba(76,175,130,0.25)",
                name="Total Savings",
            ))
            fig4.update_layout(
                height=300, xaxis_tickangle=-45,
                margin=dict(t=10, b=60, l=10, r=10),
                plot_bgcolor=C_BG, paper_bgcolor="rgba(0,0,0,0)",
                yaxis_title="₹ Saved",
                font=dict(color="#cccccc"),
                xaxis=dict(gridcolor="#333"), yaxis=dict(gridcolor="#333"),
            )
            st.plotly_chart(fig4, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — OPERATIONS VIEW
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.header("Operations View")

    # ── SECTION 1: FORECAST vs ACTUAL ────────────────────────────────────────
    st.subheader("📈 Forecast vs Actual Sales — per Item")
    st.caption("Last 60 days of actual sales + 14-day forecast. Select property and item.")

    if not fc_df.empty:
        # Use full dataset for item list so switching property does not lose options
        items_list = sorted(fc_df["item_name"].dropna().unique().tolist())
        if items_list:
            sel_item = st.selectbox("Select item", items_list, key="fc_item")

            # Filter to selected item, then apply property filter
            item_data = fc_df[fc_df["item_name"] == sel_item].copy()
            if sel_prop != "All Properties" and "property_id" in item_data.columns:
                item_data = item_data[item_data["property_id"] == sel_prop]
                y_label = f"Units Sold ({sel_prop})"
            else:
                y_label = "Units Sold (all 5 properties, summed)"

            actual_raw   = item_data[item_data["series_type"] == "actual"]
            forecast_raw = item_data[item_data["series_type"] == "forecast"]

            # KEY FIX: aggregate by date — without this, 5 property rows per date
            # plot as a wild zig-zag. Sum actuals; mean forecasts (each property
            # independently forecasts the same future period).
            actual   = (actual_raw.groupby("date")["value"]
                        .sum().reset_index().sort_values("date"))
            forecast = (forecast_raw.groupby("date")["value"]
                        .mean().reset_index().sort_values("date"))

            fig_fc = go.Figure()

            # Actual sales as bars (clean, easy to read daily volume)
            if not actual.empty:
                fig_fc.add_trace(go.Bar(
                    x=actual["date"], y=actual["value"],
                    name="Actual Sales",
                    marker_color=C_BLUE, opacity=0.75,
                ))

            # Forecast as a line overlay
            if not forecast.empty:
                fig_fc.add_trace(go.Scatter(
                    x=forecast["date"], y=forecast["value"],
                    mode="lines+markers", name="14-day Forecast",
                    line=dict(color=C_GREEN, width=3),
                    marker=dict(size=7, color=C_GREEN),
                ))

            # Dashed vertical line separating history from forecast
            if not actual.empty and not forecast.empty:
                cutoff_x = str(actual["date"].max())
                fig_fc.add_shape(type="line",
                    x0=cutoff_x, x1=cutoff_x, y0=0, y1=1,
                    xref="x", yref="paper",
                    line=dict(color="#aaaaaa", dash="dash", width=1),
                )
                fig_fc.add_annotation(
                    x=cutoff_x, y=1, xref="x", yref="paper",
                    text="Forecast →", showarrow=False,
                    xanchor="left", yanchor="top",
                    font=dict(color="#aaaaaa", size=11),
                )

            fig_fc.update_layout(
                height=360,
                plot_bgcolor=C_BG, paper_bgcolor="rgba(0,0,0,0)",
                legend_orientation="h",
                xaxis_title="Date",
                yaxis_title=y_label,
                margin=dict(t=10, b=30, l=10, r=10),
                font=dict(color="#cccccc"),
                xaxis=dict(gridcolor="#333"),
                yaxis=dict(gridcolor="#333"),
                bargap=0.15,
            )
            st.plotly_chart(fig_fc, use_container_width=True)
        else:
            st.info("No items found.")

    st.divider()

    # ── SECTION 2: ORDER RECOMMENDATIONS ─────────────────────────────────────
    st.subheader("🛒 Recommended Order Quantities")
    st.caption("Today's procurement actions. Items sorted by urgency.")

    if not order_tbl.empty:
        tbl = fp(order_tbl)
        tbl = fc(tbl)

        # Urgency filter
        urg_opts = ["URGENT", "ROUTINE", "HOLD"]
        sel_urg = st.multiselect(
            "Filter by urgency",
            options=urg_opts, default=["URGENT", "ROUTINE"],
            key="urg_filter",
        )
        if sel_urg and "order_urgency" in tbl.columns:
            tbl = tbl[tbl["order_urgency"].isin(sel_urg)]

        # Sort by urgency priority
        urg_order = {"URGENT": 0, "ROUTINE": 1, "HOLD": 2}
        if "order_urgency" in tbl.columns:
            tbl = tbl.copy()
            tbl["_sort"] = tbl["order_urgency"].map(urg_order).fillna(3)
            tbl = tbl.sort_values("_sort").drop(columns=["_sort"])

        # Select & rename columns
        show_cols = [c for c in [
            "property_id", "item_name", "category",
            "current_stock", "days_stock_remaining",
            "recommended_order_qty", "estimated_order_cost",
            "order_urgency", "stockout_risk", "wastage_risk",
        ] if c in tbl.columns]
        tbl_show = tbl[show_cols].copy()
        tbl_show.columns = [c.replace("_", " ").title() for c in show_cols]

        # Colour-code urgency with dark-mode readable colours
        def style_urgency(val):
            colours = {
                "URGENT":  "background-color:#5C1A1A; color:#FF9999; font-weight:bold",
                "ROUTINE": "background-color:#1A3A1A; color:#88CC88; font-weight:bold",
                "HOLD":    "background-color:#3A3A1A; color:#DDCC55; font-weight:bold",
            }
            return colours.get(val, "")

        if "Order Urgency" in tbl_show.columns:
            st.dataframe(
                tbl_show.style.applymap(style_urgency, subset=["Order Urgency"]),
                use_container_width=True, height=360,
            )
        else:
            st.dataframe(tbl_show, use_container_width=True, height=360)

    st.divider()

    # ── SECTION 3: LOW STOCK ALERT PANEL ─────────────────────────────────────
    st.subheader("🚨 Low Stock Alerts")
    st.caption("Items at immediate stockout risk — order today.")

    if not low_stock.empty:
        ls = fp(low_stock)
        if ls.empty:
            st.success("✅ No low-stock alerts for this property.")
        else:
            alert_cols = [c for c in [
                "property_id", "item_name", "category",
                "current_stock", "days_stock_remaining",
                "recommended_order_qty", "order_urgency",
            ] if c in ls.columns]
            ls_show = ls[alert_cols].copy()
            ls_show.columns = [c.replace("_", " ").title() for c in alert_cols]

            st.error(f"⚠️ {len(ls_show)} items require immediate attention")
            st.dataframe(ls_show, use_container_width=True, height=280)
    else:
        st.success("✅ No urgent low-stock alerts.")

    st.divider()

    # ── SECTION 4: WASTAGE HEATMAP ────────────────────────────────────────────
    st.subheader("🔥 Wastage by Item — Monthly")
    st.caption(
        "Monthly wastage cost per item. Darker red = higher wastage. "
        "Filter by category using the sidebar."
    )

    if not heatmap_df.empty:
        hm = fc(heatmap_df)
        hm = hm[hm["baseline_wastage_cost"] > 0]  # only items with actual wastage

        if hm.empty:
            st.info("No wastage data for this category.")
        else:
            # Pivot: rows=item, cols=month
            pivot = (
                hm.groupby(["item_name", "period"])["baseline_wastage_cost"]
                .sum().unstack(fill_value=0)
            )
            # Sort by total wastage descending, keep top 15
            pivot = pivot.loc[pivot.sum(axis=1).nlargest(15).index]

            # Round to nearest hundred for readability
            pivot_k = (pivot / 1000).round(1)

            fig_hm = px.imshow(
                pivot_k,
                color_continuous_scale="YlOrRd",
                aspect="auto",
                labels=dict(color="Wastage (₹K)"),
                text_auto=".0f",
            )
            fig_hm.update_traces(textfont_size=9)
            fig_hm.update_layout(
                height=420,
                xaxis_title="Month",
                yaxis_title="",
                margin=dict(t=10, b=60, l=10, r=10),
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#cccccc"),
                coloraxis_colorbar=dict(title="₹K"),
            )
            fig_hm.update_xaxes(tickangle=-45)
            st.plotly_chart(fig_hm, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — INVENTORY HEALTH
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.header("Inventory Health")

    # ── SECTION 1: INVENTORY TURNOVER RATIO ──────────────────────────────────
    st.subheader("🔄 Inventory Turnover Ratio by Category")
    st.caption(
        "Higher turnover = stock moves faster = less sitting on shelves. "
        "Target: >0.3 for perishables."
    )

    if not inv_health.empty:
        h = fp(inv_health)
        h = fc(h)

        if "category" in h.columns and "inventory_turnover_rate" in h.columns:
            turnover = (
                h.groupby("category")["inventory_turnover_rate"]
                .mean().reset_index()
                .sort_values("inventory_turnover_rate", ascending=False)
            )
            turnover["label"] = turnover["inventory_turnover_rate"].apply(lambda x: f"{x:.2f}")

            fig_turn = go.Figure(go.Bar(
                x=turnover["inventory_turnover_rate"],
                y=turnover["category"],
                orientation="h",
                text=turnover["label"],
                textposition="outside",
                marker=dict(
                    color=turnover["inventory_turnover_rate"],
                    colorscale="RdYlGn",
                    cmin=0.15, cmax=0.45,
                    showscale=False,
                ),
            ))
            fig_turn.add_shape(type="line",
                x0=0.30, x1=0.30, y0=0, y1=1,
                xref="x", yref="paper",
                line=dict(color="#aaaaaa", dash="dash", width=1),
            )
            fig_turn.add_annotation(
                x=0.30, y=1, xref="x", yref="paper",
                text="Target 0.30", showarrow=False,
                xanchor="left", yanchor="top",
                font=dict(color="#aaaaaa", size=11),
            )
            fig_turn.update_layout(
                height=350,
                xaxis_title="Avg Turnover Rate",
                plot_bgcolor=C_BG, paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=10, b=20, l=10, r=60),
                font=dict(color="#cccccc"),
                xaxis=dict(gridcolor="#333"), yaxis=dict(gridcolor="#333"),
            )
            st.plotly_chart(fig_turn, use_container_width=True)

    st.divider()

    # ── SECTION 2: DAYS OF STOCK REMAINING ───────────────────────────────────
    st.subheader("📅 Days of Stock Remaining")
    st.caption(
        "How many days each item-property combination can sustain at current demand. "
        "Green = healthy buffer. Red = immediate reorder needed."
    )

    if not inv_health.empty:
        h = fp(inv_health)
        h = fc(h)

        if "days_of_stock_remaining" in h.columns and "item_name" in h.columns:
            # Average across properties for a clean per-item view
            dsr = (
                h.groupby(["item_name", "category"])
                ["days_of_stock_remaining"]
                .mean().reset_index()
                .sort_values("days_of_stock_remaining", ascending=True)
            )
            dsr["days_rounded"] = dsr["days_of_stock_remaining"].round(1)

            # Colour: red < 2d, amber 2-5d, green > 5d
            dsr["colour"] = dsr["days_of_stock_remaining"].apply(
                lambda x: C_RED if x < 2 else (C_AMBER if x < 5 else C_GREEN)
            )
            # Show only items with <= 15 days (actionable range)
            dsr_show = dsr[dsr["days_of_stock_remaining"] <= 15].copy()

            if dsr_show.empty:
                st.success("✅ All items have more than 15 days of stock.")
            else:
                fig_dsr = go.Figure(go.Bar(
                    x=dsr_show["days_rounded"],
                    y=dsr_show["item_name"],
                    orientation="h",
                    text=dsr_show["days_rounded"].apply(lambda x: f"{x}d"),
                    textposition="outside",
                    marker_color=dsr_show["colour"],
                ))
                fig_dsr.add_shape(type="line",
                    x0=3, x1=3, y0=0, y1=1,
                    xref="x", yref="paper",
                    line=dict(color=C_RED, dash="dash", width=1),
                )
                fig_dsr.add_annotation(
                    x=3, y=1, xref="x", yref="paper",
                    text="Critical (<3d)", showarrow=False,
                    xanchor="left", yanchor="top",
                    font=dict(color=C_RED, size=10),
                )
                fig_dsr.add_shape(type="line",
                    x0=7, x1=7, y0=0, y1=1,
                    xref="x", yref="paper",
                    line=dict(color=C_AMBER, dash="dot", width=1),
                )
                fig_dsr.add_annotation(
                    x=7, y=0.92, xref="x", yref="paper",
                    text="Reorder (7d)", showarrow=False,
                    xanchor="left", yanchor="top",
                    font=dict(color=C_AMBER, size=10),
                )
                fig_dsr.update_layout(
                    height=max(300, len(dsr_show) * 28),
                    xaxis_title="Days of Stock",
                    xaxis_range=[0, 17],
                    plot_bgcolor=C_BG, paper_bgcolor="rgba(0,0,0,0)",
                    margin=dict(t=10, b=20, l=10, r=60),
                    font=dict(color="#cccccc"),
                    xaxis=dict(gridcolor="#333"), yaxis=dict(gridcolor="#333"),
                )
                st.plotly_chart(fig_dsr, use_container_width=True)

    st.divider()

    # ── SECTION 3: TOP WASTAGE ITEMS ─────────────────────────────────────────
    st.subheader("🗑️ Top Wastage Items — Baseline vs Optimised")
    st.caption(
        "Items ranked by total 2-year wastage cost. Green bar shows what optimised "
        "ordering would have cost — the gap is your savings opportunity."
    )

    if not top_waste.empty:
        tw = fc(top_waste)
        if tw.empty:
            tw = top_waste.copy()  # fallback: ignore category filter for this chart

        tw = tw.head(15).sort_values("total_wastage_cost", ascending=True)

        fig_tw = go.Figure()
        fig_tw.add_trace(go.Bar(
            y=tw["item_name"], x=tw["total_wastage_cost"],
            orientation="h", name="Baseline",
            marker_color=C_RED, opacity=0.85,
        ))
        fig_tw.add_trace(go.Bar(
            y=tw["item_name"], x=tw["opt_wastage_cost"],
            orientation="h", name="Optimised",
            marker_color=C_GREEN, opacity=0.95,
        ))
        # Savings labels on the right
        for _, row in tw.iterrows():
            fig_tw.add_annotation(
                x=row["total_wastage_cost"],
                y=row["item_name"],
                text=f"  ↓{row['reduction_pct']:.0f}%",
                showarrow=False,
                xanchor="left",
                font=dict(size=10, color=C_GREEN),
            )
        fig_tw.update_layout(
            barmode="overlay",
            height=450,
            xaxis_title="Wastage Cost (₹)",
            legend_orientation="h",
            plot_bgcolor=C_BG, paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(t=10, b=20, l=10, r=120),
            font=dict(color="#cccccc"),
            xaxis=dict(gridcolor="#333"), yaxis=dict(gridcolor="#333"),
        )
        st.plotly_chart(fig_tw, use_container_width=True)