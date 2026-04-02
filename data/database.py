"""
data/database.py
SQLite-based local storage for caching stock data and news.
Uses SQLAlchemy ORM for clean querying.
"""

import sqlite3
import pandas as pd
from datetime import datetime
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "stock_data.db")


def get_connection():
    return sqlite3.connect(DB_PATH)


def init_db():
    """Create tables if they don't exist."""
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS stock_prices (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            ds TEXT NOT NULL,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume INTEGER,
            sma_20 REAL,
            sma_50 REAL,
            rsi REAL,
            macd REAL,
            daily_return REAL,
            volatility REAL,
            bb_upper REAL,
            bb_lower REAL,
            fetched_at TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(ticker, ds)
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS news_articles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            title TEXT,
            source TEXT,
            published_at TEXT,
            url TEXT,
            sentiment_label TEXT,
            sentiment_score REAL,
            fetched_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS forecasts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            ds TEXT NOT NULL,
            yhat REAL,
            yhat_lower REAL,
            yhat_upper REAL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(ticker, ds)
        )
    """)

    conn.commit()
    conn.close()


def save_stock_data(df: pd.DataFrame, ticker: str):
    """Upsert stock price data into DB."""
    conn = get_connection()
    df["ticker"] = ticker
    cols = ["ticker", "ds", "open", "high", "low", "close", "volume",
            "sma_20", "sma_50", "rsi", "macd", "daily_return",
            "volatility", "bb_upper", "bb_lower"]
    
    existing_cols = [c for c in cols if c in df.columns]
    df_save = df[existing_cols].copy()
    df_save["ds"] = df_save["ds"].astype(str).str[:10]  # keep date only
    
    df_save.to_sql("stock_prices", conn, if_exists="append", index=False,
                   method="ignore") if False else None

    # Use INSERT OR REPLACE for upsert
    for _, row in df_save.iterrows():
        placeholders = ", ".join(["?" for _ in existing_cols])
        col_names = ", ".join(existing_cols)
        vals = tuple(row[c] if c in row else None for c in existing_cols)
        try:
            conn.execute(
                f"INSERT OR REPLACE INTO stock_prices ({col_names}) VALUES ({placeholders})",
                vals
            )
        except Exception as e:
            print(f"DB insert error: {e}")
    
    conn.commit()
    conn.close()


def load_stock_data(ticker: str, days: int = 365) -> pd.DataFrame:
    """Load stock data from DB for a given ticker."""
    conn = get_connection()
    query = f"""
        SELECT * FROM stock_prices
        WHERE ticker = ?
        ORDER BY ds DESC
        LIMIT {days}
    """
    df = pd.read_sql(query, conn, params=(ticker,))
    conn.close()
    if not df.empty:
        df["ds"] = pd.to_datetime(df["ds"])
        df = df.sort_values("ds").reset_index(drop=True)
    return df


def save_news(articles: list[dict], ticker: str):
    """Save news articles to DB."""
    conn = get_connection()
    for a in articles:
        try:
            conn.execute("""
                INSERT INTO news_articles (ticker, title, source, published_at, url, sentiment_label, sentiment_score)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                ticker,
                a.get("title", ""),
                a.get("source", ""),
                a.get("published_at", ""),
                a.get("url", ""),
                a.get("sentiment_label", ""),
                a.get("sentiment_score", 0.0),
            ))
        except Exception as e:
            print(f"News DB error: {e}")
    conn.commit()
    conn.close()


def load_news(ticker: str, limit: int = 20) -> pd.DataFrame:
    """Load latest news for a ticker from DB."""
    conn = get_connection()
    df = pd.read_sql("""
        SELECT * FROM news_articles WHERE ticker = ?
        ORDER BY fetched_at DESC LIMIT ?
    """, conn, params=(ticker, limit))
    conn.close()
    return df


def save_forecast(forecast_df: pd.DataFrame, ticker: str):
    """Save Prophet forecast results to DB."""
    conn = get_connection()
    for _, row in forecast_df.iterrows():
        try:
            conn.execute("""
                INSERT OR REPLACE INTO forecasts (ticker, ds, yhat, yhat_lower, yhat_upper)
                VALUES (?, ?, ?, ?, ?)
            """, (ticker, str(row["ds"])[:10], row["yhat"], row["yhat_lower"], row["yhat_upper"]))
        except Exception as e:
            print(f"Forecast DB error: {e}")
    conn.commit()
    conn.close()


def get_db_stats() -> dict:
    """Return summary stats about what's stored in DB."""
    conn = get_connection()
    stats = {}
    try:
        stats["total_price_records"] = conn.execute("SELECT COUNT(*) FROM stock_prices").fetchone()[0]
        stats["unique_tickers"] = conn.execute("SELECT COUNT(DISTINCT ticker) FROM stock_prices").fetchone()[0]
        stats["total_news"] = conn.execute("SELECT COUNT(*) FROM news_articles").fetchone()[0]
        stats["total_forecasts"] = conn.execute("SELECT COUNT(*) FROM forecasts").fetchone()[0]
    except Exception:
        pass
    conn.close()
    return stats