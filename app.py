import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
import math
import os
from datetime import datetime, timedelta

# ---------------------------------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="Smart Inventory & Demand Forecast System",
    page_icon="📦",
    layout="wide"
)

# ---------------------------------------------------------
# 2. DATA GENERATION & PREPROCESSING PIPELINE
# ---------------------------------------------------------
@st.cache_data
def load_or_generate_data():
    """Generates synthetic historical sales data if not present."""
    data_file = "sales_data.csv"
    
    if os.path.exists(data_file):
        df = pd.read_csv(data_file)
        df['date'] = pd.to_datetime(df['date'])
        return df

    np.random.seed(42)
    start_date = datetime(2025, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(365)]
    
    products = [
        {'id': 101, 'name': 'Wireless Mouse', 'base_demand': 25, 'price': 500},
        {'id': 102, 'name': 'Mechanical Keyboard', 'base_demand': 12, 'price': 2500},
        {'id': 103, 'name': 'Gaming Headset', 'base_demand': 18, 'price': 1800},
        {'id': 104, 'name': 'USB-C Hub', 'base_demand': 35, 'price': 800}
    ]
    
    data = []
    for date in dates:
        day_of_week = date.weekday()
        month = date.month
        is_weekend = 1 if day_of_week in [5, 6] else 0
        
        for prod in products:
            weekend_factor = 1.35 if is_weekend else 1.0
            season_factor = 1.25 if month in [10, 11, 12] else 1.0
            noise = np.random.normal(1, 0.12)
            
            units_sold = max(1, int(prod['base_demand'] * weekend_factor * season_factor * noise))
            
            data.append({
                'date': date,
                'product_id': prod['id'],
                'product_name': prod['name'],
                'price': prod['price'],
                'units_sold': units_sold,
                'day_of_week': day_of_week,
                'month': month,
                'is_weekend': is_weekend
            })
            
    df = pd.DataFrame(data)
    df = df.sort_values(['product_id', 'date'])
    
    # Feature Engineering (Lag Features)
    df['lag_sales_1'] = df.groupby('product_id')['units_sold'].shift(1).fillna(df['units_sold'].mean())
    df['lag_sales_7'] = df.groupby('product_id')['units_sold'].shift(7).fillna(df['units_sold'].mean())
    
    df.to_csv(data_file, index=False)
    return df

# ---------------------------------------------------------
# 3. MACHINE LEARNING MODEL TRAINING PIPELINE
# ---------------------------------------------------------
@st.cache_resource
def train_demand_model(df):
    """Trains an XGBoost Regressor model on sales data."""
    features = ['product_id', 'day_of_week', 'month', 'is_weekend', 'lag_sales_1', 'lag_sales_7']
    target = 'units_sold'
    
    X = df[features]
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = XGBRegressor(n_estimators=100, learning_rate=0.05, max_depth=4, random_state=42)
    model.fit(X_train, y_train)
    
    return model

# Load Data and Train Model
df = load_or_generate_data()
model = train_demand_model(df)

# ---------------------------------------------------------
# 4. USER INTERFACE & SIDEBAR CONTROLS
# ---------------------------------------------------------
st.title("📦 Smart Inventory Management & Demand Prediction System")
st.caption("Driven by Python, XGBoost Machine Learning, and Automated Optimization Logic")

st.sidebar.header("🕹️ Inventory Controls")

# Product Selector
product_names = df['product_name'].unique()
selected_product = st.sidebar.selectbox("Select Product", product_names)

# Filter Product Data
product_df = df[df['product_name'] == selected_product].sort_values('date')
prod_id = product_df['product_id'].iloc[0]

# Inventory Parameters
current_stock = st.sidebar.number_input("Current Stock Available", min_value=0, value=65, step=5)
lead_time_days = st.sidebar.number_input("Supplier Lead Time (Days)", min_value=1, value=5)
holding_cost = st.sidebar.number_input("Holding Cost per Unit (₹)", min_value=1.0, value=15.0)
ordering_cost = st.sidebar.number_input("Ordering Cost per Order (₹)", min_value=10.0, value=400.0)

# ---------------------------------------------------------
# 5. PREDICTION & INVENTORY LOGIC ENGINE
# ---------------------------------------------------------
last_entry = product_df.iloc[-1]

# Predict Next Day Demand
input_features = pd.DataFrame([{
    'product_id': prod_id,
    'day_of_week': 0,
    'month': last_entry['month'],
    'is_weekend': 0,
    'lag_sales_1': last_entry['units_sold'],
    'lag_sales_7': last_entry['lag_sales_7']
}])

predicted_daily_demand = max(1, int(model.predict(input_features)[0]))
predicted_7_day_demand = predicted_daily_demand * 7
predicted_30_day_demand = predicted_daily_demand * 30

# Calculations (ROP & EOQ)
std_dev = product_df['units_sold'].std()
safety_stock = int(1.65 * std_dev * math.sqrt(lead_time_days))
reorder_point = int((predicted_daily_demand * lead_time_days) + safety_stock)

annual_demand = predicted_daily_demand * 365
eoq = int(math.sqrt((2 * annual_demand * ordering_cost) / holding_cost))

# ---------------------------------------------------------
# 6. DASHBOARD DISPLAY & METRICS
# ---------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Current Stock Level", f"{current_stock} Units")
col2.metric("Predicted 7-Day Demand", f"{predicted_7_day_demand} Units")
col3.metric("Reorder Point (ROP)", f"{reorder_point} Units")
col4.metric("Economic Order Qty (EOQ)", f"{eoq} Units")

st.markdown("---")

# Low Stock Alert Trigger
st.subheader("⚠️ Stock Status Notification")
if current_stock <= reorder_point:
    st.error(f"🚨 **CRITICAL LOW STOCK ALERT!** Stock level ({current_stock}) is below or equal to Reorder Point ({reorder_point}). Place order of **{eoq} units** immediately.")
else:
    st.success(f"✅ **STOCK LEVEL OPTIMAL!** Current stock level ({current_stock}) is above Safety Stock limits.")

st.markdown("---")

# Visual Analytics
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("📈 Historical Sales Trend (Last 60 Days)")
    fig_line = px.line(
        product_df.tail(60),
        x='date',
        y='units_sold',
        title=f"Sales History for {selected_product}",
        labels={'units_sold': 'Units Sold', 'date': 'Date'}
    )
    st.plotly_chart(fig_line, use_container_width=True)

with chart_col2:
    st.subheader("📊 Threshold Breakdown")
    metrics_data = pd.DataFrame({
        'Category': ['Current Stock', 'Safety Stock', 'Reorder Point'],
        'Units': [current_stock, safety_stock, reorder_point]
    })
    fig_bar = px.bar(
        metrics_data,
        x='Category',
        y='Units',
        color='Category',
        title="Stock Level vs Reorder Metrics",
        text_auto=True
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# Data Table Display
with st.expander("📄 View Historical Dataset Sample"):
    st.dataframe(product_df.tail(20))