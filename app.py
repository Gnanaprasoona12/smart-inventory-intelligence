import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from datetime import timedelta

st.set_page_config(page_title="Smart Inventory Intelligence", page_icon="📦", layout="wide")
st.title("📦 Smart Inventory Intelligence")
st.caption("Inventory analytics, demand forecasting and reorder support for small retailers")

@st.cache_data
def sample_data():
    rng = np.random.default_rng(12)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=180)
    rows = []
    for p, base in [("SKU-101", 18), ("SKU-102", 11), ("SKU-103", 25), ("SKU-104", 8), ("SKU-105", 15)]:
        for i, d in enumerate(dates):
            seasonal = 1 + 0.18 * np.sin(2*np.pi*i/7) + 0.12*np.sin(2*np.pi*i/30)
            qty = max(0, int(rng.poisson(base * seasonal)))
            rows.append([d, p, qty])
    return pd.DataFrame(rows, columns=["date", "product_id", "units_sold"])

sales = sample_data()
with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload sales CSV", type=["csv"])
    st.caption("Expected columns: date, product_id, units_sold")
    st.divider()
    st.subheader("Inventory")
    st.write("Demo stock levels are preloaded. Edit them below.")

if uploaded:
    try:
        raw = pd.read_csv(uploaded)
        raw.columns = [c.strip().lower() for c in raw.columns]
        required = {"date", "product_id", "units_sold"}
        if not required.issubset(raw.columns):
            st.error("CSV must contain date, product_id and units_sold.")
            st.stop()
        sales = raw[list(required)].copy()
        sales["date"] = pd.to_datetime(sales["date"], errors="coerce")
        sales["units_sold"] = pd.to_numeric(sales["units_sold"], errors="coerce")
        sales = sales.dropna()
        if sales.empty:
            st.error("No valid sales rows found.")
            st.stop()
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        st.stop()

products = sorted(sales.product_id.astype(str).unique())
default_stock = {p: int(max(10, sales[sales.product_id.astype(str)==p].units_sold.mean()*5)) for p in products}
stock_df = pd.DataFrame({"product_id": products, "current_stock": [default_stock[p] for p in products],
                         "lead_time_days": [5]*len(products), "safety_stock": [10]*len(products)})
edited = st.sidebar.data_editor(stock_df, hide_index=True, use_container_width=True, key="stock_editor")
edited["current_stock"] = pd.to_numeric(edited["current_stock"], errors="coerce").fillna(0).clip(lower=0)
edited["lead_time_days"] = pd.to_numeric(edited["lead_time_days"], errors="coerce").fillna(5).clip(lower=1)
edited["safety_stock"] = pd.to_numeric(edited["safety_stock"], errors="coerce").fillna(10).clip(lower=0)

# Build daily product-level supervised learning features.
def features_for(group):
    g = group.sort_values("date").copy()
    g["dayofweek"] = g.date.dt.dayofweek
    g["month"] = g.date.dt.month
    g["lag_1"] = g.units_sold.shift(1)
    g["lag_7"] = g.units_sold.shift(7)
    g["rolling_7"] = g.units_sold.shift(1).rolling(7).mean()
    return g.dropna()

predictions, metrics = [], []
for p in products:
    g = features_for(sales[sales.product_id.astype(str)==p])
    if len(g) < 20:
        avg = float(sales[sales.product_id.astype(str)==p].units_sold.mean())
        forecast = max(0, avg)
        mae = np.nan
    else:
        cols = ["dayofweek", "month", "lag_1", "lag_7", "rolling_7"]
        X, y = g[cols], g["units_sold"]
        split = max(1, int(len(g)*0.8))
        model = RandomForestRegressor(n_estimators=120, random_state=42, min_samples_leaf=2)
        model.fit(X.iloc[:split], y.iloc[:split])
        valid_pred = model.predict(X.iloc[split:]) if split < len(g) else np.array([])
        mae = mean_absolute_error(y.iloc[split:], valid_pred) if len(valid_pred) else np.nan
        model.fit(X, y)
        last = g.iloc[-1]
        future = []
        history = list(sales[sales.product_id.astype(str)==p].sort_values("date").units_sold.astype(float))
        for step in range(1, 8):
            day = sales.date.max() + timedelta(days=step)
            row = pd.DataFrame([{
                "dayofweek": day.dayofweek, "month": day.month,
                "lag_1": history[-1], "lag_7": history[-7] if len(history)>=7 else history[-1],
                "rolling_7": float(np.mean(history[-7:]))
            }])
            val = max(0, float(model.predict(row[cols])[0]))
            future.append(val)
            history.append(val)
        forecast = float(np.sum(future))
    predictions.append({"product_id": p, "forecast_7d": round(forecast, 1), "mae": round(float(mae), 2) if not np.isnan(mae) else None})
pred = pd.DataFrame(predictions).merge(edited, on="product_id", how="left")
pred["avg_daily_demand"] = pred["forecast_7d"] / 7
pred["reorder_point"] = pred["avg_daily_demand"] * pred["lead_time_days"] + pred["safety_stock"]
pred["recommended_order"] = np.ceil(np.maximum(0, pred["forecast_7d"] + pred["safety_stock"] - pred["current_stock"])).astype(int)
pred["stock_status"] = np.where(pred.current_stock <= pred.reorder_point, "Reorder", "Healthy")

total_sales = int(sales.units_sold.sum())
c1,c2,c3,c4 = st.columns(4)
c1.metric("Units sold in dataset", f"{total_sales:,}")
c2.metric("Products tracked", len(products))
c3.metric("Products needing reorder", int((pred.stock_status=="Reorder").sum()))
c4.metric("Average daily sales", f"{sales.groupby('date').units_sold.sum().mean():.1f}")

tab1, tab2, tab3 = st.tabs(["Overview", "Demand forecast", "Reorder planner"])
with tab1:
    st.subheader("Sales trend")
    trend = sales.groupby("date", as_index=False).units_sold.sum()
    st.line_chart(trend.set_index("date"))
    st.subheader("Product sales")
    st.bar_chart(sales.groupby("product_id").units_sold.sum())
with tab2:
    st.subheader("7-day demand forecast")
    st.dataframe(pred[["product_id","forecast_7d","mae"]], use_container_width=True, hide_index=True)
    st.caption("Random Forest regression with calendar, lag and rolling-average features. MAE is calculated on a chronological holdout split.")
with tab3:
    st.subheader("Inventory recommendations")
    st.dataframe(pred[["product_id","current_stock","lead_time_days","safety_stock","reorder_point","recommended_order","stock_status"]], use_container_width=True, hide_index=True)
    st.download_button("Download reorder recommendations", pred.to_csv(index=False), "reorder_recommendations.csv", "text/csv")

st.info("Demo note: forecasts are estimates from the supplied sales history. Validate with real business data before making purchasing decisions.")
