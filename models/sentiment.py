"""
models/sentiment.py
NLP sentiment analysis on financial news headlines.
Uses HuggingFace FinBERT (finance-specific) with CPU fallback.
"""

import re
from typing import Optional

# Lazy load to avoid slow startup
_pipeline = None


def _get_pipeline():
    """Lazily load the sentiment pipeline."""
    global _pipeline
    if _pipeline is None:
        try:
            from transformers import pipeline
            # FinBERT: trained specifically on financial text
            _pipeline = pipeline(
                "text-classification",
                model="ProsusAI/finbert",
                tokenizer="ProsusAI/finbert",
                device=-1,  # CPU
                max_length=512,
                truncation=True,
            )
            print("FinBERT loaded successfully.")
        except Exception as e:
            print(f"FinBERT load failed ({e}), using rule-based fallback.")
            _pipeline = "fallback"
    return _pipeline


def analyze_sentiment(texts: list[str]) -> list[dict]:
    """
    Analyze sentiment for a list of news headlines.
    Returns list of {label, score, text} dicts.
    Label: 'positive' | 'negative' | 'neutral'
    """
    if not texts:
        return []

    pipe = _get_pipeline()

    results = []
    for text in texts:
        clean = _clean_text(text)
        if not clean:
            continue

        if pipe == "fallback":
            result = _rule_based_sentiment(clean)
        else:
            try:
                out = pipe(clean[:512])[0]
                result = {
                    "label": out["label"].lower(),
                    "score": round(out["score"], 3),
                }
            except Exception:
                result = _rule_based_sentiment(clean)

        results.append({
            "text": text,
            "label": result["label"],
            "score": result["score"],
        })

    return results


def _clean_text(text: str) -> str:
    """Basic text cleanup."""
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^\w\s.,!?'-]", " ", text)
    return text.strip()


def _rule_based_sentiment(text: str) -> dict:
    """
    Simple lexicon-based sentiment for when FinBERT is unavailable.
    Uses finance-specific positive/negative word lists.
    """
    text_lower = text.lower()

    positive_words = [
        "surge", "rally", "gain", "rise", "jump", "soar", "beat", "exceed",
        "profit", "growth", "strong", "upgrade", "bull", "record", "high",
        "positive", "outperform", "revenue", "earnings beat", "expansion",
    ]
    negative_words = [
        "fall", "drop", "decline", "loss", "crash", "plunge", "miss", "weak",
        "downgrade", "bear", "low", "negative", "underperform", "debt", "layoff",
        "recession", "cut", "risk", "concern", "warning", "sell-off",
    ]

    pos_score = sum(1 for w in positive_words if w in text_lower)
    neg_score = sum(1 for w in negative_words if w in text_lower)

    if pos_score > neg_score:
        return {"label": "positive", "score": min(0.5 + pos_score * 0.1, 0.95)}
    elif neg_score > pos_score:
        return {"label": "negative", "score": min(0.5 + neg_score * 0.1, 0.95)}
    else:
        return {"label": "neutral", "score": 0.6}


def aggregate_sentiment(sentiment_results: list[dict]) -> dict:
    """
    Compute aggregate sentiment statistics from multiple headlines.
    Returns summary dict for display.
    """
    if not sentiment_results:
        return {}

    labels = [r["label"] for r in sentiment_results]
    scores = [r["score"] for r in sentiment_results]

    pos = labels.count("positive")
    neg = labels.count("negative")
    neu = labels.count("neutral")
    total = len(labels)

    # Weighted sentiment score: +1 for positive, -1 for negative
    weighted = sum(
        r["score"] if r["label"] == "positive"
        else (-r["score"] if r["label"] == "negative" else 0)
        for r in sentiment_results
    )
    overall_score = weighted / total  # range: -1 to +1

    return {
        "positive_count": pos,
        "negative_count": neg,
        "neutral_count": neu,
        "positive_pct": round(pos / total * 100, 1),
        "negative_pct": round(neg / total * 100, 1),
        "neutral_pct": round(neu / total * 100, 1),
        "overall_score": round(overall_score, 3),
        "overall_label": (
            "🟢 Positive" if overall_score > 0.1
            else ("🔴 Negative" if overall_score < -0.1 else "🟡 Neutral")
        ),
        "total_articles": total,
    }