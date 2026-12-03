import math
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------
# PAGE CONFIG & THEME
# ---------------------------------------------------------
st.set_page_config(
    page_title="SmartStock | Inventory Intelligence",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    :root { --ink: #172033; --muted: #738097; --accent: #536dfe; }
    .stApp { background: #f5f7fb; color: var(--ink); }
    [data-testid="stSidebar"] { background: #111a2e; }
    [data-testid="stSidebar"] * { color: #e8edff !important; }
    [data-testid="stSidebar"] [data-testid="stSelectbox"] div,
    [data-testid="stSidebar"] [data-testid="stNumberInput"] input {
        background: #1c2942 !important; border-color: #354461 !important;
    }
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1500px; }
    .hero {
        background: linear-gradient(120deg, #18243d 0%, #304a88 100%);
        border-radius: 20px; padding: 26px 30px; color: white; margin-bottom: 20px;
    }
    .hero h1 { color: white; font-size: 30px; margin: 0 0 7px 0; }
    .hero p { color: #d8e2ff; margin: 0; font-size: 14px; }
    .eyebrow { text-transform: uppercase; letter-spacing: 1.5px; font-size: 11px;
        font-weight: 700; color: #a9bcff; margin-bottom: 8px; }
    .metric-card {
        background: white; border: 1px solid #e8edf5; border-radius: 16px;
        padding: 18px 20px; box-shadow: 0 4px 18px rgba(27, 43, 77, .04);
        min-height: 125px;
    }
    .metric-label { color: #758198; font-size: 12px; font-weight: 600; margin-bottom: 9px; }
    .metric-value { color: #172033; font-size: 28px; font-weight: 750; line-height: 1.1; }
    .metric-note { color: #7b879a; font-size: 11px; margin-top: 8px; }
    .section-heading { font-size: 18px; font-weight: 750; color: #1b2740; margin: 10px 0 12px; }
    .panel {
        background: white; border: 1px solid #e8edf5; border-radius: 16px;
        padding: 18px 20px; box-shadow: 0 4px 18px rgba(27, 43, 77, .03);
    }
    .status-good { background: #e8f8f0; color: #137c4b; border-radius: 10px; padding: 14px 16px; }
    .status-low { background: #fff0e9; color: #b84b24; border-radius: 10px; padding: 14px 16px; }
    .small-muted { color: #7b879a; font-size: 12px; }
    div[data-testid="stPlotlyChart"] { background: white; border-radius: 14px; }
    div[data-testid="stDataFrame"] { border: 1px solid #e8edf5; border-radius: 12px; }
    .footer { color: #9aa4b5; font-size: 11px; text-align: center; padding-top: 25px; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# DATA
# ---------------------------------------------------------
@st.cache_data
def load_or_generate_data():
    data_file = "sales_data.csv"
    if os.path.exists(data_file):
        df = pd.read_csv(data_file)
        required = {"date", "product_id", "product_name", "price", "units_sold"}
        if required.issubset(df.columns):
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.dropna(subset=["date"]).copy()
            df = df.sort_values(["product_id", "date"])
            df["day_of_week"] = df["date"].dt.dayofweek
            df["month"] = df["date"].dt.month
            df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
            if "lag_sales_1" not in df:
                df["lag_sales_1"] = df.groupby("product_id")["units_sold"].shift(1)
            if "lag_sales_7" not in df:
                df["lag_sales_7"] = df.groupby("product_id")["units_sold"].shift(7)
            mean_sales = float(df["units_sold"].mean())
            df["lag_sales_1"] = df["lag_sales_1"].fillna(mean_sales)
            df["lag_sales_7"] = df["lag_sales_7"].fillna(mean_sales)
            return df
        st.warning("sales_data.csv is missing required columns. Using generated demo data.")

    np.random.seed(42)
    start_date = datetime(2025, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(365)]
    products = [
        {"id": 101, "name": "Wireless Mouse", "base_demand": 25, "price": 500},
        {"id": 102, "name": "Mechanical Keyboard", "base_demand": 12, "price": 2500},
        {"id": 103, "name": "Gaming Headset", "base_demand": 18, "price": 1800},
        {"id": 104, "name": "USB-C Hub", "base_demand": 35, "price": 800},
        {"id": 105, "name": "smartphone", "base_demand": 45, "price": 45000},
    ]
    rows = []
    for date in dates:
        dow = date.weekday()
        weekend = int(dow in [5, 6])
        seasonal = 1.25 if date.month in [10, 11, 12] else 1.0
        for prod in products:
            weekend_factor = 1.35 if weekend else 1.0
            noise = np.random.normal(1, 0.12)
            units = max(1, int(prod["base_demand"] * weekend_factor * seasonal * noise))
            rows.append({
                "date": date, "product_id": prod["id"], "product_name": prod["name"],
                "price": prod["price"], "units_sold": units, "day_of_week": dow,
                "month": date.month, "is_weekend": weekend,
            })
    df = pd.DataFrame(rows).sort_values(["product_id", "date"])
    mean_sales = float(df["units_sold"].mean())
    df["lag_sales_1"] = df.groupby("product_id")["units_sold"].shift(1).fillna(mean_sales)
    df["lag_sales_7"] = df.groupby("product_id")["units_sold"].shift(7).fillna(mean_sales)
    try:
        df.to_csv(data_file, index=False)
    except OSError:
        pass
    return df

@st.cache_resource
def train_demand_model(df):
    features = ["product_id", "day_of_week", "month", "is_weekend", "lag_sales_1", "lag_sales_7"]
    X, y = df[features], df["units_sold"]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    model = XGBRegressor(
        n_estimators=100, learning_rate=0.05, max_depth=4,
        random_state=42, objective="reg:squarederror", n_jobs=2
    )
    model.fit(X_train, y_train)
    return model

df = load_or_generate_data()
model = train_demand_model(df)

# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 📦 SmartStock")
    st.caption("INVENTORY INTELLIGENCE")
    st.markdown("---")
    page = st.radio("WORKSPACE", ["Overview", "Products & Stock", "Forecast & Analytics"], label_visibility="visible")
    st.markdown("---")
    st.markdown("### Inventory controls")
    products = sorted(df["product_name"].dropna().unique())
    selected_product = st.selectbox("Product", products)
    product_df = df[df["product_name"] == selected_product].sort_values("date").copy()
    product_id = int(product_df["product_id"].iloc[0])
    current_stock = st.number_input("Current stock (units)", min_value=0, value=65, step=5)
    lead_time_days = st.number_input("Supplier lead time (days)", min_value=1, value=5)
    holding_cost = st.number_input("Holding cost per unit (₹)", min_value=1.0, value=15.0, step=1.0)
    ordering_cost = st.number_input("Ordering cost (₹)", min_value=10.0, value=400.0, step=50.0)
    st.markdown("---")
    st.caption("Forecast model: XGBoost")
    st.caption("Demo dataset: generated sales history")

# ---------------------------------------------------------
# CALCULATIONS
# ---------------------------------------------------------
last = product_df.iloc[-1]
tomorrow = datetime.now() + timedelta(days=1)
next_dow = tomorrow.weekday()
next_month = tomorrow.month
next_weekend = int(next_dow in [5, 6])
input_features = pd.DataFrame([{
    "product_id": product_id,
    "day_of_week": next_dow,
    "month": next_month,
    "is_weekend": next_weekend,
    "lag_sales_1": float(last["units_sold"]),
    "lag_sales_7": float(last["lag_sales_7"]),
}])
predicted_daily = max(1, int(round(float(model.predict(input_features)[0]))))
predicted_7 = predicted_daily * 7
predicted_30 = predicted_daily * 30
std_dev = float(product_df["units_sold"].std() or 0)
safety_stock = int(1.65 * std_dev * math.sqrt(lead_time_days))
rop = int(predicted_daily * lead_time_days + safety_stock)
annual_demand = predicted_daily * 365
eoq = int(math.sqrt((2 * annual_demand * ordering_cost) / holding_cost))
revenue_30 = predicted_30 * float(product_df["price"].iloc[0])

# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.markdown(f"""
<div class="hero">
  <div class="eyebrow">INVENTORY INTELLIGENCE PLATFORM</div>
  <h1>{'Dashboard overview' if page == 'Overview' else page}</h1>
  <p>Monitor stock health, forecast demand, and make smarter replenishment decisions.</p>
</div>
""", unsafe_allow_html=True)

# KPI cards
def metric_card(label, value, note):
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-label">{label}</div>
      <div class="metric-value">{value}</div>
      <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
with c1:
    metric_card("CURRENT STOCK", f"{current_stock:,}", "Units available now")
with c2:
    metric_card("7-DAY FORECAST", f"{predicted_7:,}", f"~{predicted_daily} units per day")
with c3:
    metric_card("REORDER POINT", f"{rop:,}", f"Including {safety_stock} safety stock")
with c4:
    metric_card("ECONOMIC ORDER QTY", f"{eoq:,}", "Suggested replenishment size")

st.write("")

# Stock alert
if current_stock <= rop:
    st.markdown(f"""
    <div class="status-low"><b>⚠ Low stock alert</b><br>
    Stock is at or below the reorder point. Consider placing an order for <b>{eoq:,} units</b>.</div>
    """, unsafe_allow_html=True)
else:
    st.markdown(f"""
    <div class="status-good"><b>✓ Stock level looks healthy</b><br>
    Current stock is above the reorder point by <b>{current_stock - rop:,} units</b>.</div>
    """, unsafe_allow_html=True)

st.write("")

# ---------------------------------------------------------
# OVERVIEW
# ---------------------------------------------------------
if page == "Overview":
    left, right = st.columns([1.6, 1])
    with left:
        st.markdown('<div class="section-heading">Sales performance</div>', unsafe_allow_html=True)
        recent = product_df.tail(60)
        fig = px.line(
            recent, x="date", y="units_sold",
            labels={"date": "Date", "units_sold": "Units sold"},
            title=f"{selected_product} · Last 60 days",
        )
        fig.update_traces(line=dict(width=3, color="#536dfe"))
        fig.update_layout(
            template="plotly_white", height=330, margin=dict(l=10, r=10, t=45, b=10),
            paper_bgcolor="white", plot_bgcolor="white",
            font=dict(color="#59657a"), xaxis=dict(showgrid=False),
            yaxis=dict(gridcolor="#edf1f7"),
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown('<div class="section-heading">Stock threshold</div>', unsafe_allow_html=True)
        threshold_df = pd.DataFrame({
            "Measure": ["Available stock", "Safety stock", "Reorder point"],
            "Units": [current_stock, safety_stock, rop],
        })
        bar = px.bar(
            threshold_df, x="Measure", y="Units", color="Measure",
            text="Units", title="Stock vs. inventory targets",
            color_discrete_sequence=["#536dfe", "#f5b544", "#ef765b"],
        )
        bar.update_layout(
            template="plotly_white", height=330, margin=dict(l=10, r=10, t=45, b=10),
            showlegend=False, paper_bgcolor="white", plot_bgcolor="white",
            font=dict(color="#59657a"), xaxis=dict(showgrid=False),
            yaxis=dict(gridcolor="#edf1f7"),
        )
        st.plotly_chart(bar, use_container_width=True)

    st.markdown('<div class="section-heading">Forecast snapshot</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    with f1:
        metric_card("30-DAY DEMAND", f"{predicted_30:,} units", "Estimated units to sell")
    with f2:
        metric_card("EST. 30-DAY SALES", f"₹{revenue_30:,.0f}", "Based on current product price")
    with f3:
        metric_card("SUPPLIER LEAD TIME", f"{lead_time_days} days", "Configured in inventory controls")

# ---------------------------------------------------------
# PRODUCTS & STOCK
# ---------------------------------------------------------
elif page == "Products & Stock":
    st.markdown('<div class="section-heading">Product inventory</div>', unsafe_allow_html=True)
    all_products = df.groupby(["product_id", "product_name"], as_index=False).agg(
        price=("price", "last"),
        average_daily_sales=("units_sold", "mean"),
        total_sales=("units_sold", "sum"),
    )
    all_products["Forecast / day"] = all_products["product_name"].apply(
        lambda name: predicted_daily if name == selected_product else int(round(df[df["product_name"] == name]["units_sold"].tail(30).mean()))
    )
    all_products["Stock status"] = all_products["product_name"].apply(
        lambda name: "Selected product" if name == selected_product else "Review stock"
    )
    all_products = all_products.rename(columns={
        "product_id": "Product ID", "product_name": "Product",
        "price": "Price (₹)", "average_daily_sales": "Avg. daily sales",
        "total_sales": "Historical units sold",
    })
    st.dataframe(all_products, use_container_width=True, hide_index=True)
    st.markdown('<div class="section-heading">Selected product details</div>', unsafe_allow_html=True)
    detail1, detail2, detail3 = st.columns(3)
    detail1.metric("Unit price", f"₹{float(product_df['price'].iloc[0]):,.0f}")
    detail2.metric("Historical units sold", f"{int(product_df['units_sold'].sum()):,}")
    detail3.metric("Average daily sales", f"{product_df['units_sold'].mean():.1f} units")
    with st.expander("View recent sales records"):
        st.dataframe(product_df.tail(30), use_container_width=True, hide_index=True)

# ---------------------------------------------------------
# FORECAST & ANALYTICS
# ---------------------------------------------------------
else:
    st.markdown('<div class="section-heading">Demand forecast</div>', unsafe_allow_html=True)
    fc1, fc2, fc3 = st.columns(3)
    fc1.metric("Next day", f"{predicted_daily} units")
    fc2.metric("Next 7 days", f"{predicted_7} units")
    fc3.metric("Next 30 days", f"{predicted_30} units")
    forecast_df = pd.DataFrame({
        "Period": ["Next 7 days", "Next 30 days"],
        "Forecast units": [predicted_7, predicted_30],
    })
    forecast_fig = px.bar(
        forecast_df, x="Period", y="Forecast units", text="Forecast units",
        title="Projected demand", color="Period",
        color_discrete_sequence=["#536dfe", "#87a0ff"],
    )
    forecast_fig.update_layout(
        template="plotly_white", height=350, showlegend=False,
        margin=dict(l=10, r=10, t=45, b=10), paper_bgcolor="white",
        plot_bgcolor="white", font=dict(color="#59657a"),
    )
    st.plotly_chart(forecast_fig, use_container_width=True)

    st.markdown('<div class="section-heading">Replenishment recommendation</div>', unsafe_allow_html=True)
    rec1, rec2, rec3 = st.columns(3)
    rec1.metric("Safety stock", f"{safety_stock} units")
    rec2.metric("Reorder point", f"{rop} units")
    rec3.metric("Economic order quantity", f"{eoq} units")
    st.caption("EOQ estimates an order quantity using annualized forecast demand, ordering cost, and holding cost.")

st.markdown('<div class="footer">SMARTSTOCK · Inventory planning powered by Python & XGBoost</div>', unsafe_allow_html=True)
