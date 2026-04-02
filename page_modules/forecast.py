"""
pages/forecast.py
30-day price forecasting using Prophet + evaluation metrics.
"""

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from utils.helpers import cached_stock_data
from models.forecasting import run_prophet_forecast, get_forecast_summary


def render(ticker: str, period: str):
    st.markdown("## 🔮 Price Forecast")
    st.caption("Uses Facebook Prophet time-series model trained on historical price data.")

    # ── Load Data ──────────────────────────────────────────────────────────
    with st.spinner("Loading historical data..."):
        df = cached_stock_data(ticker, "2y")  # Need 2y of data for good forecast

    if df.empty or len(df) < 60:
        st.error("Not enough historical data to generate a forecast (need at least 60 days).")
        return

    # ── Forecast Settings ──────────────────────────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        forecast_days = st.slider("Forecast Horizon (days)", min_value=7, max_value=90, value=30, step=7)
    with col2:
        show_components = st.checkbox("Show Trend Components", value=False)

    # ── Run Forecast ───────────────────────────────────────────────────────
    with st.spinner("Training Prophet model... (this may take 20-30 seconds)"):
        forecast_df, metrics = run_prophet_forecast(df, periods=forecast_days)

    current_price = df["close"].iloc[-1]
    summary = get_forecast_summary(forecast_df, current_price)

    # ── Summary Metrics ────────────────────────────────────────────────────
    st.divider()
    st.markdown("#### 📊 Forecast Summary")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Current Price", f"${summary['current_price']:,.2f}")
    with c2:
        delta_val = summary['expected_change_pct']
        st.metric(
            f"Predicted ({forecast_days}d)",
            f"${summary['predicted_30d']:,.2f}",
            delta=f"{'+' if delta_val > 0 else ''}{delta_val:.2f}%"
        )
    with c3:
        st.metric("Predicted High", f"${summary['predicted_high']:,.2f}")
    with c4:
        st.metric("Signal", summary["signal"])

    st.divider()

    # ── Forecast Chart ─────────────────────────────────────────────────────
    st.markdown("#### 📈 Historical + Forecast Chart")

    # Split into historical and future
    last_actual_date = pd.to_datetime(df["ds"].iloc[-1])
    forecast_df["ds"] = pd.to_datetime(forecast_df["ds"])
    hist_forecast = forecast_df[forecast_df["ds"] <= last_actual_date]
    future_forecast = forecast_df[forecast_df["ds"] > last_actual_date]

    fig = go.Figure()

    # Actual prices
    fig.add_trace(go.Scatter(
        x=df["ds"], y=df["close"],
        mode="lines", name="Actual Price",
        line=dict(color="#4C8BF5", width=2)
    ))

    # Historical forecast (model fit)
    fig.add_trace(go.Scatter(
        x=hist_forecast["ds"], y=hist_forecast["yhat"],
        mode="lines", name="Model Fit",
        line=dict(color="#FFA500", width=1, dash="dot"),
        opacity=0.7
    ))

    # Future forecast
    fig.add_trace(go.Scatter(
        x=future_forecast["ds"], y=future_forecast["yhat"],
        mode="lines", name=f"Forecast ({forecast_days}d)",
        line=dict(color="#00C896", width=2.5)
    ))

    # Confidence interval (future)
    fig.add_trace(go.Scatter(
        x=pd.concat([future_forecast["ds"], future_forecast["ds"][::-1]]),
        y=pd.concat([future_forecast["yhat_upper"], future_forecast["yhat_lower"][::-1]]),
        fill="toself",
        fillcolor="rgba(0,200,150,0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        name="95% Confidence",
    ))

    # Vertical line at forecast start
    # Vertical line at forecast start (shape avoids pandas/plotly datetime bug)
    last_date_str = str(last_actual_date)[:10]
    fig.add_shape(
        type="line",
        x0=last_date_str, x1=last_date_str,
        y0=0, y1=1,
        xref="x", yref="paper",
        line=dict(color="rgba(255,255,255,0.3)", dash="dash", width=1.5),
    )
    fig.add_annotation(
        x=last_date_str, y=1, yref="paper",
        text="Forecast starts",
        showarrow=False, xanchor="left",
        font=dict(color="rgba(255,255,255,0.5)", size=11),
        bgcolor="rgba(0,0,0,0.3)",
    )

    fig.update_layout(
        template="plotly_dark", height=500,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=0, r=0, t=30, b=0),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Date",
        yaxis_title="Price (USD)",
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Model Metrics ──────────────────────────────────────────────────────
    if metrics:
        st.markdown("#### 🎯 Model Evaluation Metrics")
        st.caption("Computed on held-out test set (last 30 days of historical data).")
        
        cols = st.columns(len(metrics))
        for col, (key, val) in zip(cols, metrics.items()):
            col.metric(key, str(val))

        st.info("""
        **How to interpret:**
        - **MAPE** < 5% = Excellent | 5-10% = Good | > 10% = Fair
        - **R² Score** close to 1.0 = model explains variance well
        - **RMSE/MAE** = average dollar error in predictions
        """)

    # ── Forecast Data Table ────────────────────────────────────────────────
    with st.expander("📋 View Forecast Data"):
        display = future_forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
        display.columns = ["Date", "Predicted Price", "Lower Bound", "Upper Bound"]
        display["Date"] = display["Date"].dt.strftime("%Y-%m-%d")
        for col in ["Predicted Price", "Lower Bound", "Upper Bound"]:
            display[col] = display[col].round(2)
        st.dataframe(display, use_container_width=True)