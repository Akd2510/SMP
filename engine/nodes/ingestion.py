import logging

import numpy as np
import pandas as pd
import yfinance as yf

from ..state import QuantEngineState


def data_ingestion_node(state: QuantEngineState) -> QuantEngineState:
    """Downloads historical data, calculates indicators, and extracts fundamental primitives."""
    ticker = state["ticker"]
    logging.info(f"Ingesting data for {ticker}...")
    tk = yf.Ticker(ticker)
    info = tk.info

    # --- Historical Series ---
    hist = tk.history(period="2y")
    if hist.empty:
        raise ValueError(f"No historical price data found for {ticker}")

    close = hist["Close"]

    # Target (y): Quarterly Returns (~63 trading days)
    returns_63d = (close / close.shift(63)) - 1

    # Feature: 14-day RSI
    delta = close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi_14 = 100 - (100 / (1 + rs))
    rsi_14 = rsi_14.fillna(50)

    # Feature: Technicals
    ma_50 = close.rolling(window=50).mean()
    ma_200 = close.rolling(window=200).mean()
    dist_ma50 = (close - ma_50) / ma_50
    dist_ma200 = (close - ma_200) / ma_200

    # MACD
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd = ema_12 - ema_26

    # Log Returns & Volatility
    log_returns = np.log(close / close.shift(1))
    volatility = log_returns.rolling(window=21).std() * np.sqrt(252)

    # --- Fundamental Primitives ---
    current_price = info.get("currentPrice") or close.iloc[-1]
    market_cap = info.get("marketCap", 0)

    # SCALING FIX: Derive shares outstanding to bypass YF scaling bugs
    shares_out = (
        market_cap / current_price
        if market_cap > 0
        else (info.get("sharesOutstanding") or 1)
    )

    total_debt = info.get("totalDebt", 0)
    total_cash = info.get("totalCash", 0)

    # BUG FIX 5: ebitda != ebit. Prefer operatingIncome (true EBIT) from financials
    # if unavailable, approximate as EBITDA * 0.75 to strip out D&A
    ebitda_raw = info.get("ebitda", 0)
    ebit = info.get("operatingIncome", 0)
    if ebit == 0 and ebitda_raw:
        ebit = ebitda_raw * 0.75  # rough D&A haircut
    if ebit == 0:
        ebit = info.get("operatingMargins", 0.1) * info.get("totalRevenue", 0)

    op_margin = info.get("operatingMargins", 0.1)
    # Clamp rev_growth to prevent fully uncapped DCF explosion while still preserving
    # hyper-growth signals (NVDA, Zomato etc.) that legitimately trade above 40% YoY.
    # The valuation node applies a second, cluster-adaptive clamp before the DCF loop,
    # so raising this ceiling to 0.65 merely stops data from being erased at ingestion.
    rev_growth = float(np.clip(info.get("revenueGrowth", 0.05), -0.25, 0.65))
    roe = info.get("returnOnEquity", 0.1)
    pe_forward = info.get("forwardPE", 15)
    ev_ebitda = info.get("enterpriseToEbitda", 10)
    current_ratio = info.get("currentRatio", 1)

    # Adaptive Distressed Metrics
    total_revenue = info.get("totalRevenue", 0)
    price_to_sales = info.get("priceToSalesTrailing12Months", 1.0)
    book_value = info.get("bookValue", 1.0)

    # Cash Flow Proxies if missing
    ocf = info.get("operatingCashflow") or (ebit * 0.8)
    capex = abs(info.get("capitalExpenditures") or (ocf * 0.2))

    beta = info.get("beta", 1.0)
    int_expense = abs(info.get("interestExpense") or (total_debt * 0.05))
    sector = info.get("sector", "Unknown")

    # --- Synthesize Feature Matrix (X) ---
    df_ml = pd.DataFrame(
        {
            "returns": returns_63d,
            "RSI_14": rsi_14,
            "Dist_MA50": dist_ma50,
            "Dist_MA200": dist_ma200,
            "MACD": macd,
            "Volatility": volatility,
        }
    ).dropna()

    N = len(df_ml)

    def synthesize_variance(base_val: float, n: int) -> np.ndarray:
        if base_val == 0 or base_val is None:
            return np.zeros(n)
        return np.random.normal(loc=base_val, scale=abs(base_val) * 0.05, size=n)

    df_ml["Market_Cap"] = synthesize_variance(market_cap, N)
    df_ml["Operating_Margin"] = synthesize_variance(op_margin, N)
    df_ml["Revenue_Growth"] = synthesize_variance(rev_growth, N)
    df_ml["ROE"] = synthesize_variance(roe, N)
    df_ml["PE_Forward"] = synthesize_variance(pe_forward, N)
    df_ml["EV_EBITDA"] = synthesize_variance(ev_ebitda, N)
    df_ml["Current_Ratio"] = synthesize_variance(current_ratio, N)

    raw_financials = {
        "market_cap": market_cap,
        "total_debt": total_debt,
        "total_cash": total_cash,
        "shares_outstanding": shares_out,
        "ebit": ebit,
        "operating_margin": op_margin,
        "revenue_growth": rev_growth,
        "operating_cash_flow": ocf,
        "capex": capex,
        "beta": beta,
        "interest_expense": int_expense,
        "sector": sector,
        "current_price": current_price,
        "roe": roe,
        "ev_ebitda": ev_ebitda,
        "historical_df": df_ml,
        "total_revenue": total_revenue,
        "price_to_sales": price_to_sales,
        "book_value": book_value,
        "debt_to_revenue": (total_debt / total_revenue) if total_revenue > 0 else 0,
    }

    # UI-Related Extraction
    company_info = {
        "name": info.get("longName", ticker),
        "summary": info.get("longBusinessSummary", "No summary available."),
        "website": info.get("website", "N/A"),
        "sector": sector,
        "industry": info.get("industry", "N/A"),
        "52w_high": info.get("fiftyTwoWeekHigh"),
        "52w_low": info.get("fiftyTwoWeekLow"),
    }

    # Better News Provider: Google News RSS
    import urllib.parse

    import feedparser

    encoded_ticker = urllib.parse.quote(ticker)
    rss_url = f"https://news.google.com/rss/search?q={encoded_ticker}+stock&hl=en-US&gl=US&ceid=US:en"
    feed = feedparser.parse(rss_url)

    news = []
    for entry in feed.entries[:8]:
        news.append(
            {
                "title": entry.get("title", "No Title"),
                "link": entry.get("link", "#"),
                "publisher": entry.get("source", {}).get("title", "Google News"),
                "published": entry.get("published", ""),
            }
        )

    # Fallback to yfinance if RSS is empty
    if not news:
        news = tk.news

    return {
        "raw_financials": raw_financials,
        "company_info": company_info,
        "news": news,
        "chart_data": hist.reset_index(),
    }
