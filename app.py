"""
app.py
Main Streamlit application entry point.
Stock Market Intelligence Dashboard with Forecasting & Sentiment Analysis.
"""

import streamlit as st
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

# ── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="StockSense AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Light theme */
    .stApp { background-color: #F8F9FC; color: #1A1D2E; }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #1A1D2E 0%, #2D3250 100%) !important; }
    [data-testid="stSidebar"] * { color: #FFFFFF !important; }
    h1, h2, h3, h4, p, span, label { color: #1A1D2E; }
    
    /* Metric cards */
    [data-testid="metric-container"] {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 16px;
        transition: all 0.2s ease;
    }
    [data-testid="metric-container"]:hover {
        background: rgba(255,255,255,0.07);
        border-color: rgba(76,139,245,0.4);
    }
    
    
    /* Headers */
    h1, h2, h3 { font-weight: 700; }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(255,255,255,0.03);
        border-radius: 10px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #AAAAAA;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(76,139,245,0.2) !important;
        color: #4C8BF5 !important;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Divider */
    hr { border-color: rgba(255,255,255,0.07); }
    
    /* Scrollbar */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(76,139,245,0.4); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ── Initialize DB ──────────────────────────────────────────────────────────
try:
    from data.database import init_db
    init_db()
except Exception as e:
    st.warning(f"DB init warning: {e}")

# ── Imports ────────────────────────────────────────────────────────────────
from data.ingest import POPULAR_TICKERS
from utils.helpers import get_period_options
from page_modules import overview, forecast, sentiment_page, analysis

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 10px 0 20px'>
        <h1 style='font-size:28px; margin:0'>📈 StockSense</h1>
        <p style='color:#4C8BF5; margin:4px 0 0; font-size:13px'>AI-Powered Market Intelligence</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🔍 Select Stock")

    # Quick pick or custom
    input_mode = st.radio("Input mode", ["Popular Stocks", "Custom Ticker"], horizontal=True, label_visibility="collapsed")

    if input_mode == "Popular Stocks":
        selection = st.selectbox("Choose a stock:", list(POPULAR_TICKERS.keys()))
        ticker = POPULAR_TICKERS[selection]
    else:
        ticker = st.text_input("Enter ticker symbol:", value="AAPL", placeholder="e.g. TSLA, AMZN").upper().strip()

    st.markdown("### 📅 Time Period")
    period_options = get_period_options()
    selected_period_label = st.select_slider(
        "Select period:", options=list(period_options.keys()), value="1 Year"
    )
    period = period_options[selected_period_label]

    st.divider()

    # About section
    with st.expander("ℹ️ About this Dashboard"):
        st.markdown("""
        **StockSense AI** combines:
        - 📡 **Live Data** via Yahoo Finance API
        - 🔮 **Forecasting** using Facebook Prophet
        - 🧠 **Sentiment NLP** using FinBERT
        - 💾 **SQLite** local data caching
        - 📊 **Technical Analysis** (RSI, MACD, Bollinger Bands)
        
        *Built as a portfolio project for Data Science roles.*
        """)

    st.markdown("""
    <div style='position:fixed; bottom:20px; padding:10px; opacity:0.5; font-size:11px'>
        Data from Yahoo Finance · Not financial advice
    </div>
    """, unsafe_allow_html=True)

# ── Main Content ───────────────────────────────────────────────────────────
st.markdown(f"""
<div style='padding: 8px 0 16px'>
    <h1 style='margin:0; font-size:36px'>Stock Market Intelligence</h1>
    <p style='color:#888; margin:4px 0 0'>Real-time analysis · AI forecasting · NLP sentiment · for <span style='color:#4C8BF5; font-weight:600'>{ticker}</span></p>
</div>
""", unsafe_allow_html=True)

# ── Navigation Tabs ─────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊  Overview",
    "🔮  Forecast",
    "📰  Sentiment",
    "📐  Technical Analysis",
])

with tab1:
    overview.render(ticker, period)

with tab2:
    forecast.render(ticker, period)

with tab3:
    sentiment_page.render(ticker, period)

with tab4:
    analysis.render(ticker, period)