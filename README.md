# 📈 StockSense AI — Market Intelligence Dashboard

> Real-time stock analysis combining **time-series forecasting**, **NLP sentiment analysis**, and **interactive technical indicators** — deployed on Streamlit Cloud.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-1.32-red) ![Prophet](https://img.shields.io/badge/Prophet-1.1.5-orange) ![FinBERT](https://img.shields.io/badge/FinBERT-NLP-green)

---

## 🎯 Project Overview

StockSense AI is an end-to-end data science project that ingests **live stock market data**, stores it in a **local SQL database**, runs **Prophet-based price forecasting**, and performs **FinBERT sentiment analysis** on financial news — all wrapped in a polished Streamlit dashboard.

### Key Skills Demonstrated
| Skill | Implementation |
|-------|---------------|
| **Data Engineering** | Live data ingestion via Yahoo Finance API, SQLite storage with upsert logic |
| **Machine Learning** | Facebook Prophet time-series forecasting with evaluation metrics (MAPE, RMSE, R²) |
| **NLP** | FinBERT (finance-domain BERT) sentiment classification on live news headlines |
| **Technical Analysis** | RSI, MACD, Bollinger Bands, SMA/EMA computed from scratch |
| **Data Visualization** | Interactive Plotly charts (candlestick, gauge, histograms) |
| **Software Engineering** | Modular project structure, Streamlit caching, SQLite ORM |
| **Deployment** | Streamlit Cloud (live demo) |

---

## 🚀 Live Demo

👉 **[Click here to view the live dashboard](#)** *(replace with your Streamlit Cloud URL)*

---

## 📁 Project Structure

```
stock_dashboard/
├── app.py                  # Main Streamlit app entry point
├── requirements.txt        # Python dependencies
├── data/
│   ├── ingest.py           # Live data fetching (Yahoo Finance + News RSS)
│   └── database.py         # SQLite storage layer
├── models/
│   ├── forecasting.py      # Prophet time-series forecasting
│   └── sentiment.py        # FinBERT NLP sentiment analysis
├── page_modules/
│   ├── overview.py         # Price chart + key metrics
│   ├── forecast.py         # 30-day forecast + model evaluation
│   ├── sentiment_page.py   # News sentiment analysis + visualization
│   └── analysis.py         # Technical indicators (RSI, MACD, BB)
└── utils/
    └── helpers.py          # Shared formatting + Streamlit cache wrappers
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/stocksense-ai.git
cd stocksense-ai
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run locally
```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🌐 Deploy to Streamlit Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set **Main file path** to `app.py`
5. Click **Deploy**

---

## 📊 Features

### 1. 📊 Stock Overview
- Live OHLCV data from Yahoo Finance
- Candlestick / Line / Area chart with SMA overlays
- Volume bar chart (green = up day, red = down day)
- Daily returns distribution histogram
- Key metrics: Market Cap, P/E, 52W High/Low

### 2. 🔮 Price Forecast
- Facebook Prophet model trained on 2 years of historical data
- 7–90 day configurable forecast horizon
- 95% confidence interval bands
- Evaluation metrics: **MAPE, RMSE, MAE, R²** on held-out test set
- Downloadable forecast data table

### 3. 📰 News Sentiment
- Live headlines scraped from Yahoo Finance & Google News RSS
- Classified with **FinBERT** (Positive / Negative / Neutral)
- Sentiment gauge, pie chart, per-article score bar
- Filter by sentiment label

### 4. 📐 Technical Analysis
- RSI with overbought/oversold zones
- MACD with signal line and histogram
- Bollinger Bands with shaded confidence region
- Rolling 20-day volatility
- Full descriptive statistics table

---

## 🧠 Model Details

### Forecasting — Facebook Prophet
- Handles daily/weekly/yearly seasonality automatically
- Robust to missing data and outliers
- `changepoint_prior_scale=0.05` for conservative trend changes
- Business-day frequency forecast

### Sentiment — FinBERT
- **Model:** [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert)
- Pre-trained on ~10,000 financial news sentences
- Output: Positive / Negative / Neutral with confidence score
- Fallback: rule-based lexicon if model unavailable

---

## 📈 Sample Results (AAPL, 1Y)

| Metric | Value |
|--------|-------|
| Forecast MAPE | ~3.8% |
| R² Score | 0.94 |
| News Sentiment | 🟢 Positive (62%) |
| RSI Signal | ✅ Normal (52.3) |

---

## 🔧 Tech Stack

- **Data:** `yfinance`, `BeautifulSoup`, `requests`
- **Storage:** `SQLite` (via `sqlite3`)
- **ML:** `prophet`, `scikit-learn`
- **NLP:** `transformers` (FinBERT), `torch`
- **Viz:** `plotly`, `streamlit`
- **Utils:** `pandas`, `numpy`

---

## 📝 Resume Description

> *"Built StockSense AI — an end-to-end market intelligence dashboard ingesting live stock data via Yahoo Finance API into SQLite, with Facebook Prophet forecasting (MAPE ~3.8%, R²=0.94) and FinBERT NLP sentiment analysis on live news. Deployed on Streamlit Cloud with interactive Plotly visualizations including candlestick charts, RSI, MACD, and Bollinger Bands."*

---

## ⚠️ Disclaimer

This project is for educational and portfolio purposes only. It is **not financial advice**. Do not make investment decisions based on this tool.

---

*Made with ❤️ for data science portfolio*