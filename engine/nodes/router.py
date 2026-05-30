import logging

from ..state import QuantEngineState

# yfinance sector strings vary by region/stock. Map all known variants
# to a canonical category to avoid misrouting (e.g. IDEA.NS returns
# "Communication Services" not "Telecommunications").
_CYCLICAL_SECTORS = {
    "Telecommunications",
    "Communication Services",  # yfinance US/India variant
    "Telecom",
    "Utilities",
    "Energy",
    "Basic Materials",
    "Consumer Cyclical",
    "Real Estate",
    "Industrials",
}

_FINANCIAL_SECTORS = {
    "Financial",
    "Financial Services",
    "Banking",
    "Insurance",
    "Asset Management",
}


def sector_router_node(state: QuantEngineState) -> QuantEngineState:
    """Classifies entity into financial profile clusters with refined distress logic."""
    fin = state["raw_financials"]
    sector = fin["sector"]
    logging.info(f"Routing sector profile for {state['ticker']}...")

    mc = fin["market_cap"]
    debt = fin["total_debt"]
    ebit = fin["ebit"]  # already corrected in ingestion (true EBIT)
    interest = fin["interest_expense"]
    revenue = fin.get("total_revenue", 1)

    # Debt-to-Market-Cap ratio
    de_ratio = (debt / mc) if mc > 0 else 999

    # Debt-to-Revenue: a >3x reading is a hard distress flag regardless of sector
    # (e.g. IDEA: ₹2.4T debt / ₹0.44T revenue = 5.4x — clearly distressed)
    debt_to_revenue = (debt / revenue) if revenue > 0 else 999

    # Interest Coverage (EBIT / Interest)
    int_coverage = (ebit / interest) if interest > 0 else (100 if ebit >= 0 else -1)

    # Negative EBIT = business is not covering its operating costs
    is_negative_ebit = ebit < 0

    is_cyclical = sector in _CYCLICAL_SECTORS
    is_financially_weak = (de_ratio > 1.5 and int_coverage < 2.5) or is_negative_ebit

    # Hard triggers for distress — any one is sufficient
    is_hard_distressed = (
        debt_to_revenue > 3.0  # debt dwarfs revenue (like IDEA)
        or de_ratio > 3.0  # extreme leverage vs market cap
        or int_coverage < 0  # EBIT cannot service interest
        or (is_negative_ebit and debt_to_revenue > 1.5)  # loss-making AND leveraged
    )

    if is_hard_distressed or (is_cyclical and is_financially_weak):
        cluster = "cyclical_distressed"
    elif sector in _FINANCIAL_SECTORS:
        cluster = "financials"
    else:
        cluster = "growth_tech"

    logging.info(
        f"Router: sector={sector}, D/Rev={debt_to_revenue:.1f}x, "
        f"D/MC={de_ratio:.1f}x, ICR={int_coverage:.1f}x → {cluster}"
    )
    return {"cluster_profile": cluster}
