import logging

import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from ..state import QuantEngineState


def nlp_sentiment_node(state: QuantEngineState) -> QuantEngineState:
    """Extracts sentiment from news headlines in the state."""
    ticker = state["ticker"]
    news = state["news"]
    logging.info(f"Analyzing sentiment for {ticker}...")

    analyzer = SentimentIntensityAnalyzer()
    scores = []

    for item in news[:5]:
        title = item.get("title", "")
        if title:
            scores.append(analyzer.polarity_scores(title)["compound"])

    mean_compound = np.mean(scores) if scores else 0.0
    s_m = float(np.clip(mean_compound * 0.10, -0.10, 0.10))

    fin = state["raw_financials"]
    fin["sentiment_modifier"] = s_m

    return {"raw_financials": fin}
