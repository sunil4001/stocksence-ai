"""
data/ingest.py
Live stock data ingestion using yfinance + news from NewsAPI / RSS fallback.
"""

import yfinance as yf
import pandas as pd
import requests
from bs4 import BeautifulSoup
from datetime import datetime, timedelta
import time

# ── Popular tickers users can pick from ──────────────────────────────────────
POPULAR_TICKERS = {
    "Apple (AAPL)": "AAPL",
    "Google (GOOGL)": "GOOGL",
    "Microsoft (MSFT)": "MSFT",
    "Amazon (AMZN)": "AMZN",
    "Tesla (TSLA)": "TSLA",
    "NVIDIA (NVDA)": "NVDA",
    "Meta (META)": "META",
    "Netflix (NFLX)": "NFLX",
    "Reliance (RELIANCE.NS)": "RELIANCE.NS",
    "TCS (TCS.NS)": "TCS.NS",
}


def fetch_stock_data(ticker: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    """
    Fetch OHLCV data from Yahoo Finance.
    Returns a clean DataFrame with technical indicators.
    """
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(period=period, interval=interval)

        if df.empty:
            return pd.DataFrame()

        df = df.reset_index()
        df.columns = [c.lower() for c in df.columns]
        df = df.rename(columns={"date": "ds"})

        # Add basic technical indicators manually (no ta lib dependency issues)
        df = _add_technical_indicators(df)

        return df

    except Exception as e:
        print(f"Error fetching {ticker}: {e}")
        return pd.DataFrame()


def _add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate SMA, EMA, RSI, Bollinger Bands manually."""

    # Simple Moving Averages
    df["sma_20"] = df["close"].rolling(window=20).mean()
    df["sma_50"] = df["close"].rolling(window=50).mean()

    # Exponential Moving Average
    df["ema_12"] = df["close"].ewm(span=12, adjust=False).mean()
    df["ema_26"] = df["close"].ewm(span=26, adjust=False).mean()

    # MACD
    df["macd"] = df["ema_12"] - df["ema_26"]
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()

    # RSI
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=14).mean()
    avg_loss = loss.rolling(window=14).mean()
    rs = avg_gain / avg_loss
    df["rsi"] = 100 - (100 / (1 + rs))

    # Bollinger Bands
    df["bb_mid"] = df["close"].rolling(window=20).mean()
    df["bb_std"] = df["close"].rolling(window=20).std()
    df["bb_upper"] = df["bb_mid"] + 2 * df["bb_std"]
    df["bb_lower"] = df["bb_mid"] - 2 * df["bb_std"]

    # Daily return
    df["daily_return"] = df["close"].pct_change() * 100

    # Volatility (rolling std of returns)
    df["volatility"] = df["daily_return"].rolling(window=20).std()

    return df


def fetch_stock_info(ticker: str) -> dict:
    """Fetch company info / metadata."""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        return {
            "name": info.get("longName", ticker),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "market_cap": info.get("marketCap", 0),
            "pe_ratio": info.get("trailingPE", 0),
            "52w_high": info.get("fiftyTwoWeekHigh", 0),
            "52w_low": info.get("fiftyTwoWeekLow", 0),
            "dividend_yield": info.get("dividendYield", 0),
            "description": info.get("longBusinessSummary", ""),
        }
    except Exception:
        return {}


def fetch_news_rss(ticker: str, company_name: str = "", max_articles: int = 15) -> list[dict]:
    """
    Fetch recent news headlines via Yahoo Finance RSS (no API key needed).
    Falls back to Google News RSS.
    """
    articles = []
    query = company_name if company_name else ticker

    # Try Yahoo Finance RSS
    urls = [
        f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US",
        f"https://news.google.com/rss/search?q={query}+stock&hl=en-US&gl=US&ceid=US:en",
    ]

    for url in urls:
        try:
            resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
            soup = BeautifulSoup(resp.content, "xml")
            items = soup.find_all("item")

            for item in items[:max_articles]:
                title = item.find("title")
                pub_date = item.find("pubDate")
                link = item.find("link")

                if title:
                    articles.append({
                        "title": title.text.strip(),
                        "published_at": pub_date.text if pub_date else str(datetime.now()),
                        "url": link.text if link else "",
                        "source": "Yahoo Finance" if "yahoo" in url else "Google News",
                    })

            if articles:
                break
        except Exception as e:
            print(f"RSS fetch error: {e}")
            continue

    return articles[:max_articles]


def get_multiple_stocks_summary(tickers: list[str]) -> pd.DataFrame:
    """Quick summary comparison of multiple tickers (used in Overview page)."""
    rows = []
    for ticker in tickers:
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            hist = stock.history(period="5d")
            if not hist.empty:
                current = hist["Close"].iloc[-1]
                prev = hist["Close"].iloc[-2] if len(hist) > 1 else current
                change_pct = ((current - prev) / prev) * 100
                rows.append({
                    "Ticker": ticker,
                    "Price": round(current, 2),
                    "Change %": round(change_pct, 2),
                    "Market Cap": info.get("marketCap", 0),
                    "Volume": int(hist["Volume"].iloc[-1]),
                    "52W High": info.get("fiftyTwoWeekHigh", 0),
                    "52W Low": info.get("fiftyTwoWeekLow", 0),
                })
        except Exception:
            continue
        time.sleep(0.3)  # be polite to Yahoo API
    return pd.DataFrame(rows)