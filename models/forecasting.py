"""
models/forecasting.py
Time-series forecasting using Facebook Prophet.
Returns forecast DataFrame + evaluation metrics.
"""

import pandas as pd
import numpy as np
from datetime import datetime

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False


def run_prophet_forecast(df: pd.DataFrame, periods: int = 30) -> tuple[pd.DataFrame, dict]:
    """
    Train Prophet model and forecast next N days.
    
    Args:
        df: DataFrame with 'ds' (datetime) and 'close' columns
        periods: Number of future days to forecast
    
    Returns:
        (forecast_df, metrics_dict)
    """
    if not PROPHET_AVAILABLE:
        return _simple_forecast(df, periods)

    # Prepare Prophet input
    prophet_df = df[["ds", "close"]].copy()
    prophet_df = prophet_df.rename(columns={"close": "y"})
    prophet_df["ds"] = pd.to_datetime(prophet_df["ds"])
    prophet_df = prophet_df.dropna()

    # Split: last 30 days for validation
    split_idx = max(len(prophet_df) - 30, int(len(prophet_df) * 0.85))
    train = prophet_df.iloc[:split_idx]
    test = prophet_df.iloc[split_idx:]

    # Train model
    model = Prophet(
        daily_seasonality=False,
        weekly_seasonality=True,
        yearly_seasonality=True,
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10,
        interval_width=0.95,
    )
    model.fit(train)

    # Forecast including test period + future
    future = model.make_future_dataframe(periods=periods + len(test), freq="B")  # Business days
    forecast = model.predict(future)

    # Compute metrics on test set
    metrics = _compute_metrics(test, forecast)

    # Return only future forecast rows + historical
    return forecast, metrics


def _compute_metrics(test_df: pd.DataFrame, forecast_df: pd.DataFrame) -> dict:
    """Compute MAPE, RMSE, MAE on held-out test set."""
    try:
        merged = test_df.merge(
            forecast_df[["ds", "yhat"]],
            on="ds", how="inner"
        )
        if merged.empty:
            return {}

        actual = merged["y"].values
        predicted = merged["yhat"].values

        mape = np.mean(np.abs((actual - predicted) / actual)) * 100
        rmse = np.sqrt(np.mean((actual - predicted) ** 2))
        mae = np.mean(np.abs(actual - predicted))
        r2 = 1 - np.sum((actual - predicted) ** 2) / np.sum((actual - np.mean(actual)) ** 2)

        return {
            "MAPE (%)": round(mape, 2),
            "RMSE": round(rmse, 2),
            "MAE": round(mae, 2),
            "R² Score": round(r2, 3),
            "Test Samples": len(merged),
        }
    except Exception as e:
        print(f"Metrics error: {e}")
        return {}


def _simple_forecast(df: pd.DataFrame, periods: int) -> tuple[pd.DataFrame, dict]:
    """
    Fallback: simple linear trend + rolling mean forecast
    when Prophet is not installed.
    """
    df = df.copy()
    df["ds"] = pd.to_datetime(df["ds"])
    df = df.sort_values("ds")
    
    last_price = df["close"].iloc[-1]
    last_date = df["ds"].iloc[-1]
    
    # Simple momentum-based forecast
    recent_return = df["close"].pct_change().tail(20).mean()
    
    future_dates = pd.bdate_range(start=last_date, periods=periods + 1)[1:]
    prices = [last_price * (1 + recent_return) ** i for i in range(1, periods + 1)]
    std = df["close"].tail(30).std()
    
    future_df = pd.DataFrame({
        "ds": future_dates,
        "yhat": prices,
        "yhat_lower": [p - 1.96 * std for p in prices],
        "yhat_upper": [p + 1.96 * std for p in prices],
        "trend": prices,
    })
    
    # Concat historical
    hist_df = df[["ds", "close"]].rename(columns={"close": "yhat"}).copy()
    hist_df["yhat_lower"] = hist_df["yhat"] - std
    hist_df["yhat_upper"] = hist_df["yhat"] + std
    hist_df["trend"] = hist_df["yhat"]
    
    full = pd.concat([hist_df, future_df], ignore_index=True)
    return full, {"Note": "Using simple trend forecast (install Prophet for better accuracy)"}


def get_forecast_summary(forecast_df: pd.DataFrame, current_price: float) -> dict:
    """Extract key insights from the forecast."""
    future = forecast_df.tail(30)
    predicted_price = future["yhat"].iloc[-1]
    change_pct = ((predicted_price - current_price) / current_price) * 100
    
    return {
        "current_price": round(current_price, 2),
        "predicted_30d": round(predicted_price, 2),
        "expected_change_pct": round(change_pct, 2),
        "predicted_high": round(future["yhat_upper"].max(), 2),
        "predicted_low": round(future["yhat_lower"].min(), 2),
        "signal": "📈 Bullish" if change_pct > 2 else ("📉 Bearish" if change_pct < -2 else "➡️ Neutral"),
    }