"""
pages/sentiment_page.py
News sentiment analysis page using FinBERT NLP model.
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from utils.helpers import cached_news, cached_stock_info, sentiment_color
from models.sentiment import analyze_sentiment, aggregate_sentiment


def render(ticker: str, period: str):
    st.markdown("## 📰 News Sentiment Analysis")
    st.caption("Headlines analyzed using FinBERT — a BERT model fine-tuned on financial text.")

    # ── Load Data ──────────────────────────────────────────────────────────
    info = cached_stock_info(ticker)
    company_name = info.get("name", ticker)

    with st.spinner(f"Fetching latest news for {company_name}..."):
        articles = cached_news(ticker, company_name)

    if not articles:
        st.warning("No news articles found. Try a different ticker or check your connection.")
        return

    # ── Run Sentiment ──────────────────────────────────────────────────────
    with st.spinner("Analyzing sentiment with FinBERT... (first run may take ~30s to load model)"):
        headlines = [a["title"] for a in articles]
        sentiment_results = analyze_sentiment(headlines)

    # Merge results back
    for i, article in enumerate(articles):
        if i < len(sentiment_results):
            article["sentiment_label"] = sentiment_results[i]["label"]
            article["sentiment_score"] = sentiment_results[i]["score"]
        else:
            article["sentiment_label"] = "neutral"
            article["sentiment_score"] = 0.5

    agg = aggregate_sentiment(sentiment_results)

    # ── Aggregate Summary ──────────────────────────────────────────────────
    st.divider()
    st.markdown("#### 🧠 Overall Market Sentiment")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Overall Signal", agg.get("overall_label", "N/A"))
    with c2:
        st.metric("🟢 Positive", f"{agg.get('positive_count', 0)} ({agg.get('positive_pct', 0)}%)")
    with c3:
        st.metric("🔴 Negative", f"{agg.get('negative_count', 0)} ({agg.get('negative_pct', 0)}%)")
    with c4:
        st.metric("🟡 Neutral", f"{agg.get('neutral_count', 0)} ({agg.get('neutral_pct', 0)}%)")

    st.divider()

    # ── Sentiment Distribution Chart ───────────────────────────────────────
    col_chart, col_score = st.columns([1, 1])

    with col_chart:
        st.markdown("#### 📊 Sentiment Distribution")
        labels = ["Positive", "Negative", "Neutral"]
        values = [agg.get("positive_count", 0), agg.get("negative_count", 0), agg.get("neutral_count", 0)]
        colors = ["#00C896", "#FF4B4B", "#FFA500"]

        pie_fig = go.Figure(go.Pie(
            labels=labels, values=values,
            marker_colors=colors,
            hole=0.5,
            textfont=dict(size=14),
        ))
        pie_fig.update_layout(
            template="plotly_dark",
            height=280,
            margin=dict(l=0, r=0, t=20, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            showlegend=True,
        )
        st.plotly_chart(pie_fig, use_container_width=True)

    with col_score:
        st.markdown("#### 📉 Sentiment Score Gauge")
        score = agg.get("overall_score", 0)
        gauge_fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=score,
            delta={"reference": 0, "valueformat": ".3f"},
            gauge={
                "axis": {"range": [-1, 1], "tickwidth": 1},
                "bar": {"color": "#00C896" if score >= 0 else "#FF4B4B"},
                "steps": [
                    {"range": [-1, -0.1], "color": "rgba(255,75,75,0.3)"},
                    {"range": [-0.1, 0.1], "color": "rgba(255,165,0,0.3)"},
                    {"range": [0.1, 1], "color": "rgba(0,200,150,0.3)"},
                ],
                "threshold": {"line": {"color": "white", "width": 2}, "thickness": 0.75, "value": 0},
            },
            title={"text": "Sentiment Score (-1 to +1)"},
            number={"valueformat": ".3f"},
        ))
        gauge_fig.update_layout(
            template="plotly_dark",
            height=280,
            margin=dict(l=20, r=20, t=50, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(gauge_fig, use_container_width=True)

    # ── Individual Headlines ───────────────────────────────────────────────
    st.markdown("#### 🗞️ Latest Headlines with Sentiment")

    filter_label = st.selectbox("Filter by sentiment:", ["All", "Positive", "Negative", "Neutral"])

    for article in articles:
        label = article.get("sentiment_label", "neutral")
        score = article.get("sentiment_score", 0.5)

        if filter_label != "All" and label != filter_label.lower():
            continue

        color = sentiment_color(label)
        emoji = "🟢" if label == "positive" else ("🔴" if label == "negative" else "🟡")

        with st.container():
            col_emoji, col_content = st.columns([0.08, 0.92])
            with col_emoji:
                st.markdown(f"<div style='font-size:24px; margin-top:10px'>{emoji}</div>", unsafe_allow_html=True)
            with col_content:
                title = article.get("title", "")
                url = article.get("url", "#")
                source = article.get("source", "")
                pub = article.get("published_at", "")[:16] if article.get("published_at") else ""

                st.markdown(
                    f"[**{title}**]({url})",
                    unsafe_allow_html=False
                )
                st.caption(
                    f"**{label.capitalize()}** (confidence: {score:.0%}) | {source} | {pub}"
                )
            st.divider()

    # ── Sentiment Timeline ─────────────────────────────────────────────────
    if len(articles) >= 5:
        st.markdown("#### 📅 Sentiment Score by Article")
        scores_df = pd.DataFrame([{
            "headline": a["title"][:60] + "...",
            "score": (a["sentiment_score"] if a["sentiment_label"] == "positive"
                      else (-a["sentiment_score"] if a["sentiment_label"] == "negative" else 0)),
            "label": a["sentiment_label"],
        } for a in articles])

        bar_colors = [sentiment_color(l) for l in scores_df["label"]]
        bar_fig = go.Figure(go.Bar(
            x=scores_df.index,
            y=scores_df["score"],
            marker_color=bar_colors,
            text=scores_df["label"],
            textposition="auto",
        ))
        bar_fig.update_layout(
            template="plotly_dark",
            height=300,
            margin=dict(l=0, r=0, t=10, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Article #",
            yaxis_title="Sentiment Score",
            showlegend=False,
        )
        bar_fig.add_hline(y=0, line_dash="dash", line_color="rgba(255,255,255,0.3)")
        st.plotly_chart(bar_fig, use_container_width=True)