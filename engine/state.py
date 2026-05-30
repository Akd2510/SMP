from typing import Any, Dict, List, Optional, TypedDict

import pandas as pd


class QuantEngineState(TypedDict):
    ticker: str
    raw_financials: Dict[str, Any]
    cluster_profile: str
    selected_features: List[str]
    feature_weights: Dict[str, float]
    valuation_dashboard: Dict[str, Any]
    valuation_reasoning: Dict[str, Any]  # scenario ranges, reasoning, confidence

    # UI-Related Fields
    company_info: Dict[str, Any]
    news: List[Dict[str, Any]]
    chart_data: Optional[pd.DataFrame]
