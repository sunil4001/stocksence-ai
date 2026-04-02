"""
pages/overview.py
Market Overview page — live prices, key metrics, candlestick chart.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from utils.helpers import (
    format_large_number, format_pct, color_metric,
    cached_stock_data, cached_stock_info, get_period_options
)
from data.ingest import POPULAR_TICKERS


def render(ticker: str, period: str):
    st.markdown("## 📊 Stock Overview")

    # ── Load Data ─────────────────────────────────────────────────────────
    with st.spinner(f"Fetching live data for {ticker}..."):
        df = cached_stock_data(ticker, period)
        info = cached_stock_info(ticker)

    if df.empty:
        st.error(f"Could not fetch data for **{ticker}**. Please check the ticker symbol.")
        return

    # ── Company Header ─────────────────────────────────────────────────────
    col_name, col_sector = st.columns([3, 1])
    with col_name:
        name = info.get("name", ticker)
        st.markdown(f"### {name} `{ticker}`")
        st.caption(f"**Sector:** {info.get('sector','N/A')} | **Industry:** {info.get('industry','N/A')}")
    with col_sector:
        current_price = df["close"].iloc[-1]
        prev_price = df["close"].iloc[-2] if len(df) > 1 else current_price
        day_change = ((current_price - prev_price) / prev_price) * 100
        st.metric(
            "Current Price",
            f"${current_price:,.2f}",
            delta=f"{format_pct(day_change)}",
        )

    st.divider()

    # ── KPI Metrics Row ────────────────────────────────────────────────────
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric("Market Cap", format_large_number(info.get("market_cap", 0)))
    with m2:
        pe = info.get("pe_ratio", 0)
        st.metric("P/E Ratio", f"{pe:.1f}" if pe else "N/A")
    with m3:
        st.metric("52W High", f"${info.get('52w_high', 0):,.2f}")
    with m4:
        st.metric("52W Low", f"${info.get('52w_low', 0):,.2f}")
    with m5:
        dy = info.get("dividend_yield", 0)
        st.metric("Dividend Yield", f"{dy*100:.2f}%" if dy else "N/A")

    st.divider()

    # ── Candlestick Chart ──────────────────────────────────────────────────
    st.markdown("#### 📈 Price Chart with Moving Averages")
    chart_type = st.radio("Chart Type", ["Candlestick", "Line", "Area"], horizontal=True)

    fig = go.Figure()

    if chart_type == "Candlestick":
        fig.add_trace(go.Candlestick(
            x=df["ds"], open=df["open"], high=df["high"],
            low=df["low"], close=df["close"],
            name="OHLC",
            increasing_line_color="#00C896",
            decreasing_line_color="#FF4B4B",
        ))
    elif chart_type == "Line":
        fig.add_trace(go.Scatter(
            x=df["ds"], y=df["close"], mode="lines",
            name="Close", line=dict(color="#4C8BF5", width=2)
        ))
    else:  # Area
        fig.add_trace(go.Scatter(
            x=df["ds"], y=df["close"], mode="lines",
            fill="tozeroy", name="Close",
            line=dict(color="#4C8BF5", width=2),
            fillcolor="rgba(76,139,245,0.15)"
        ))

    # Add moving averages
    if "sma_20" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["ds"], y=df["sma_20"], mode="lines",
            name="SMA 20", line=dict(color="#FFA500", width=1.5, dash="dot")
        ))
    if "sma_50" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["ds"], y=df["sma_50"], mode="lines",
            name="SMA 50", line=dict(color="#9B59B6", width=1.5, dash="dot")
        ))

    fig.update_layout(
        template="plotly_dark",
        height=480,
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=0, r=0, t=10, b=0),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Volume Chart ───────────────────────────────────────────────────────
    st.markdown("#### 📦 Volume")
    colors = ["#00C896" if r >= 0 else "#FF4B4B" for r in df["daily_return"].fillna(0)]
    vol_fig = go.Figure(go.Bar(
        x=df["ds"], y=df["volume"], name="Volume",
        marker_color=colors, opacity=0.7
    ))
    vol_fig.update_layout(
        template="plotly_dark", height=200,
        margin=dict(l=0, r=0, t=10, b=0),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    st.plotly_chart(vol_fig, use_container_width=True)

    # ── Returns Distribution ───────────────────────────────────────────────
    st.markdown("#### 📐 Returns Distribution")
    ret_fig = px.histogram(
        df.dropna(subset=["daily_return"]),
        x="daily_return", nbins=50,
        color_discrete_sequence=["#4C8BF5"],
        labels={"daily_return": "Daily Return (%)"},
        template="plotly_dark",
    )
    ret_fig.update_layout(
        height=280, margin=dict(l=0, r=0, t=10, b=0),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(ret_fig, use_container_width=True)

    # ── Raw Data Table ─────────────────────────────────────────────────────
    with st.expander("📋 View Raw Data"):
        display_cols = ["ds", "open", "high", "low", "close", "volume", "daily_return", "sma_20", "rsi"]
        available = [c for c in display_cols if c in df.columns]
        st.dataframe(
            df[available].tail(100).sort_values("ds", ascending=False),
            use_container_width=True
        )