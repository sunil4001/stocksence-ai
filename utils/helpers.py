"""
utils/helpers.py
Shared utility functions for formatting, caching, and UI helpers.
"""

import streamlit as st
import pandas as pd
import numpy as np


def format_large_number(n: float) -> str:
    """Format large numbers like 1.2T, 345.6B, 12.3M."""
    if not n or np.isnan(n):
        return "N/A"
    if n >= 1e12:
        return f"${n/1e12:.2f}T"
    elif n >= 1e9:
        return f"${n/1e9:.2f}B"
    elif n >= 1e6:
        return f"${n/1e6:.2f}M"
    else:
        return f"${n:,.0f}"


def format_pct(val: float, show_sign: bool = True) -> str:
    """Format percentage with color indicator."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    sign = "+" if val > 0 and show_sign else ""
    return f"{sign}{val:.2f}%"


def color_metric(val: float) -> str:
    """Return green/red color string based on positive/negative value."""
    return "🟢" if val > 0 else ("🔴" if val < 0 else "⚪")


def get_rsi_signal(rsi: float) -> str:
    """Interpret RSI value."""
    if rsi >= 70:
        return "⚠️ Overbought"
    elif rsi <= 30:
        return "⚠️ Oversold"
    else:
        return "✅ Normal"


def get_macd_signal(macd: float, signal: float) -> str:
    """Interpret MACD vs signal line."""
    if macd > signal:
        return "📈 Bullish crossover"
    else:
        return "📉 Bearish crossover"


@st.cache_data(ttl=300)  # Cache for 5 minutes
def cached_stock_data(ticker: str, period: str):
    """Cached wrapper for stock data fetching."""
    from data.ingest import fetch_stock_data
    return fetch_stock_data(ticker, period)


@st.cache_data(ttl=600)  # Cache for 10 minutes
def cached_stock_info(ticker: str):
    from data.ingest import fetch_stock_info
    return fetch_stock_info(ticker)


@st.cache_data(ttl=900)  # Cache news for 15 minutes
def cached_news(ticker: str, company_name: str = ""):
    from data.ingest import fetch_news_rss
    return fetch_news_rss(ticker, company_name)


def show_metric_card(label: str, value: str, delta: str = "", help_text: str = ""):
    """Wrapper for st.metric with optional help text."""
    st.metric(label=label, value=value, delta=delta, help=help_text)


def sentiment_color(label: str) -> str:
    colors = {"positive": "#00C896", "negative": "#FF4B4B", "neutral": "#FFA500"}
    return colors.get(label, "#888888")


def get_period_options() -> dict:
    return {
        "1 Week": "5d",
        "1 Month": "1mo",
        "3 Months": "3mo",
        "6 Months": "6mo",
        "1 Year": "1y",
        "2 Years": "2y",
        "5 Years": "5y",
    }