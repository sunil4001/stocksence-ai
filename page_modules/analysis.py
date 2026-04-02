"""
pages/analysis.py
Technical Analysis page — RSI, MACD, Bollinger Bands, correlation heatmap.
"""

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
import pandas as pd
import numpy as np
from utils.helpers import cached_stock_data, get_rsi_signal, get_macd_signal


def render(ticker: str, period: str):
    st.markdown("## 📐 Technical Analysis")
    st.caption("Advanced technical indicators to support buy/sell decision analysis.")

    # ── Load Data ──────────────────────────────────────────────────────────
    with st.spinner("Loading data..."):
        df = cached_stock_data(ticker, period)

    if df.empty or len(df) < 30:
        st.error("Not enough data for technical analysis.")
        return

    df = df.dropna(subset=["close"]).copy()
    latest = df.iloc[-1]

    # ── Signal Summary ─────────────────────────────────────────────────────
    st.markdown("#### ⚡ Technical Signals")
    s1, s2, s3, s4 = st.columns(4)

    rsi_val = latest.get("rsi", 50)
    macd_val = latest.get("macd", 0)
    macd_sig = latest.get("macd_signal", 0)
    price = latest["close"]
    sma20 = latest.get("sma_20", price)
    sma50 = latest.get("sma_50", price)

    with s1:
        rsi_sig = get_rsi_signal(rsi_val) if not np.isnan(rsi_val) else "N/A"
        st.metric("RSI (14)", f"{rsi_val:.1f}" if not np.isnan(rsi_val) else "N/A", delta=rsi_sig)
    with s2:
        macd_text = get_macd_signal(macd_val, macd_sig)
        st.metric("MACD", f"{macd_val:.3f}", delta=macd_text)
    with s3:
        sma_signal = "Above SMA20 ✅" if price > sma20 else "Below SMA20 ⚠️"
        st.metric("vs SMA 20", f"${sma20:.2f}", delta=sma_signal)
    with s4:
        sma50_signal = "Above SMA50 ✅" if price > sma50 else "Below SMA50 ⚠️"
        st.metric("vs SMA 50", f"${sma50:.2f}", delta=sma50_signal)

    st.divider()

    # ── RSI Chart ─────────────────────────────────────────────────────────
    st.markdown("#### 📊 RSI (Relative Strength Index)")
    rsi_fig = go.Figure()
    rsi_fig.add_trace(go.Scatter(
        x=df["ds"], y=df["rsi"], mode="lines",
        name="RSI", line=dict(color="#4C8BF5", width=2)
    ))
    rsi_fig.add_hline(y=70, line_dash="dash", line_color="#FF4B4B",
                       annotation_text="Overbought (70)", annotation_position="right")
    rsi_fig.add_hline(y=30, line_dash="dash", line_color="#00C896",
                       annotation_text="Oversold (30)", annotation_position="right")
    rsi_fig.add_hrect(y0=30, y1=70, fillcolor="rgba(76,139,245,0.05)", line_width=0)
    rsi_fig.update_layout(
        template="plotly_dark", height=250,
        margin=dict(l=0, r=0, t=10, b=0),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(range=[0, 100]),
    )
    st.plotly_chart(rsi_fig, use_container_width=True)

    # ── MACD Chart ─────────────────────────────────────────────────────────
    st.markdown("#### 📉 MACD (Moving Average Convergence Divergence)")
    macd_fig = go.Figure()
    macd_fig.add_trace(go.Scatter(
        x=df["ds"], y=df["macd"], mode="lines",
        name="MACD", line=dict(color="#4C8BF5", width=2)
    ))
    if "macd_signal" in df.columns:
        macd_fig.add_trace(go.Scatter(
            x=df["ds"], y=df["macd_signal"], mode="lines",
            name="Signal", line=dict(color="#FFA500", width=1.5, dash="dot")
        ))
    # Histogram
    histogram = df["macd"] - df.get("macd_signal", df["macd"])
    colors = ["#00C896" if v >= 0 else "#FF4B4B" for v in histogram]
    macd_fig.add_trace(go.Bar(x=df["ds"], y=histogram, name="Histogram", marker_color=colors, opacity=0.6))
    macd_fig.add_hline(y=0, line_dash="solid", line_color="rgba(255,255,255,0.2)")
    macd_fig.update_layout(
        template="plotly_dark", height=260,
        margin=dict(l=0, r=0, t=10, b=0),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(macd_fig, use_container_width=True)

    # ── Bollinger Bands ────────────────────────────────────────────────────
    st.markdown("#### 🎯 Bollinger Bands")
    bb_fig = go.Figure()

    bb_fig.add_trace(go.Scatter(
        x=df["ds"], y=df["close"], mode="lines",
        name="Close", line=dict(color="#4C8BF5", width=2)
    ))
    if "bb_upper" in df.columns:
        bb_fig.add_trace(go.Scatter(
            x=df["ds"], y=df["bb_upper"],
            mode="lines", name="Upper Band",
            line=dict(color="#FF4B4B", width=1, dash="dot")
        ))
        bb_fig.add_trace(go.Scatter(
            x=df["ds"], y=df["bb_lower"],
            mode="lines", name="Lower Band",
            line=dict(color="#00C896", width=1, dash="dot"),
            fill="tonexty",
            fillcolor="rgba(76,139,245,0.08)"
        ))
    if "bb_mid" in df.columns:
        bb_fig.add_trace(go.Scatter(
            x=df["ds"], y=df["bb_mid"],
            mode="lines", name="Middle (SMA20)",
            line=dict(color="#FFA500", width=1)
        ))

    bb_fig.update_layout(
        template="plotly_dark", height=350,
        margin=dict(l=0, r=0, t=10, b=0),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(bb_fig, use_container_width=True)

    # ── Volatility Chart ───────────────────────────────────────────────────
    st.markdown("#### 🌊 Rolling Volatility (20-day)")
    if "volatility" in df.columns:
        vol_fig = go.Figure(go.Scatter(
            x=df["ds"], y=df["volatility"],
            mode="lines", fill="tozeroy",
            line=dict(color="#9B59B6", width=2),
            fillcolor="rgba(155,89,182,0.15)",
            name="Volatility"
        ))
        vol_fig.update_layout(
            template="plotly_dark", height=220,
            margin=dict(l=0, r=0, t=10, b=0),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(vol_fig, use_container_width=True)

    # ── Stats Table ────────────────────────────────────────────────────────
    st.markdown("#### 📋 Descriptive Statistics")
    stats = df[["close", "volume", "daily_return", "rsi", "volatility"]].describe().round(3)
    st.dataframe(stats, use_container_width=True)