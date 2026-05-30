import logging

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from ..state import QuantEngineState


def ml_weight_optimizer_node(state: QuantEngineState) -> QuantEngineState:
    """Assigns and fits comprehensive feature matrix mapping importance."""
    df = state["raw_financials"]["historical_df"]
    logging.info(f"Optimizing ML weights across full feature matrix...")

    features = [
        "Revenue_Growth",
        "Operating_Margin",
        "ROE",
        "PE_Forward",
        "EV_EBITDA",
        "Current_Ratio",
        "RSI_14",
        "Dist_MA50",
        "Dist_MA200",
        "MACD",
        "Volatility",
    ]

    X = df[features]
    y = df["returns"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    rf = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
    rf.fit(X_scaled, y)

    weights = {
        feat: round(float(imp), 4)
        for feat, imp in zip(features, rf.feature_importances_)
    }

    return {"selected_features": features, "feature_weights": weights}
