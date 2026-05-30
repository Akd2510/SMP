import logging
from typing import Any, Dict

import numpy as np

from ..state import QuantEngineState

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────


def _make_range(mid: float, vol: float, scenario: str) -> Dict[str, float]:
    """
    Generate a [low, mid, high] uncertainty band around a scenario target.
    Bands are asymmetric and scaled to 1-year historical volatility:
      - Bear  : wider downside (tail risk), tighter upside
      - Base  : symmetric uncertainty
      - Bull  : tighter downside, wider upside (momentum optionality)
    """
    vol = float(np.clip(vol, 0.10, 0.80))
    bands = {
        "Bear": (0.55, 0.20),  # (down_factor × vol, up_factor × vol)
        "Base": (0.30, 0.30),
        "Bull": (0.18, 0.55),
    }
    d, u = bands.get(scenario, (0.30, 0.30))
    return {
        "low": round(max(0.01, mid * (1 - vol * d)), 2),
        "mid": round(mid, 2),
        "high": round(mid * (1 + vol * u), 2),
    }


def _compute_confidence(
    fin: Dict[str, Any],
    g_base: float,
    cluster: str,
    fcf_base: float,
) -> tuple[int, list[str]]:
    """
    Score model confidence 0–100 based on data completeness and model stability.
    Returns (score, list_of_quality_notes).
    """
    score = 100
    notes = []

    rev_growth_raw = fin.get("revenue_growth", 0.05)
    if abs(rev_growth_raw - g_base) > 0.02:
        score -= 5
        notes.append(
            f"Revenue growth clamped {rev_growth_raw * 100:.1f}% → {g_base * 100:.1f}% "
            f"to prevent DCF instability"
        )

    if fin.get("ebit", 0) < 0:
        score -= 10
        notes.append(
            "Negative EBIT — intrinsic DCF unreliable; relative anchors weighted higher"
        )

    capex_raw = fin.get("capex", 0)
    if capex_raw == 0:
        score -= 7
        notes.append(
            "CapEx unavailable from data source — defaulted to 40% of operating cash flow"
        )

    if fin.get("book_value", 1.0) <= 0:
        score -= 5
        notes.append("Negative book equity — ROIC computed using market-value proxy")

    if fin.get("beta", 1.0) in (1.0, None):
        score -= 3
        notes.append("Beta defaulted to 1.0 — actual market sensitivity may differ")

    dtr = fin.get("debt_to_revenue", 0)
    if dtr > 5.0:
        score -= 15
        notes.append(
            f"Extreme leverage ({dtr:.1f}× debt/revenue) — high model uncertainty"
        )
    elif dtr > 3.0:
        score -= 10
        notes.append(f"High leverage ({dtr:.1f}× debt/revenue) — survival path applied")

    if fcf_base < 0:
        score -= 8
        notes.append(
            "Negative free cash flow — DCF output anchored to relative multiples"
        )

    hist_df = fin.get("historical_df")
    if hist_df is not None and len(hist_df) < 200:
        score -= 8
        notes.append(
            f"Limited price history ({len(hist_df)} days) — volatility estimate less reliable"
        )

    if fin.get("total_revenue", 0) == 0:
        score -= 10
        notes.append(
            "Revenue data unavailable — P/S and revenue-based anchors unreliable"
        )

    return max(20, score), notes


def _generate_reasoning(
    *,
    ticker: str,
    cur_p: float,
    is_india: bool,
    fin: Dict[str, Any],
    cluster: str,
    valuation_method: str,
    is_distressed: bool,
    wacc: float,
    r_e: float,
    beta: float,
    roic: float,
    spread: float,
    fcf_base: float,
    g_base: float,
    bear_g: float,
    bull_g: float,
    ml_growth_mod: float,
    s_m: float,
    top_drivers: list,
    scenarios: Dict[str, float],
    hist_vol: float,
    mc: float,
) -> Dict[str, Any]:
    """Generate data-driven reasoning bullets for each scenario."""

    cur_sym = "₹" if is_india else "$"
    r_f_pct = "7.0%" if is_india else "4.0%"
    fcf_yield = (fcf_base / mc * 100) if mc > 0 else 0
    net_debt = fin["total_debt"] - fin["total_cash"]
    dtr = fin.get("debt_to_revenue", 0)
    rev_g_raw = fin.get("revenue_growth", 0.05)
    op_margin = fin.get("operating_margin", 0.0)
    roe = fin.get("roe", 0.0)

    # Path description
    if "Survival" in valuation_method:
        path_desc = (
            f"Debt-to-revenue of {dtr:.1f}× and negative EBIT classify {ticker} as "
            f"deep distress. Probability-weighted survival/bankruptcy scenarios applied. "
            f"These estimates reflect asymmetric binary outcomes, not traditional DCF."
        )
    elif is_distressed:
        path_desc = (
            f"Moderate distress signals (negative FCF or ROIC spread < -15%) triggered "
            f"the turnaround relative valuation path. P/S and asset-based anchors are "
            f"weighted more heavily than intrinsic DCF."
        )
    else:
        cagr_note = ""
        if scenarios["Bull"] > cur_p:
            cagr = ((scenarios["Bull"] / cur_p) ** (1 / 7) - 1) * 100
            cagr_note = f" Bull implies a {cagr:.1f}% CAGR over 7 years."
        path_desc = (
            f"Positive operating cash flow and manageable leverage support ML-Adjusted DCF. "
            f"Intrinsic equity value is cross-checked against EV/EBITDA market anchor (55/45 blend). "
            f"These are 7-year intrinsic fair value estimates, not 12-month price targets.{cagr_note}"
        )

    # ── Bear Reasoning ─────────────────────────────────────────────────────
    if "Survival" in valuation_method:
        bear_bullets = [
            f"65% probability of distressed liquidation scenario at ~{cur_sym}{cur_p * 0.10:.1f} (10% of current price)",
            f"35% probability of survival at 50% haircut to P/S anchor",
            f"Debt-to-revenue of {dtr:.1f}× leaves minimal equity buffer in a default scenario",
            f"High fixed-cost structure limits ability to cut expenses during revenue decline",
        ]
    else:
        bear_bullets = [
            f"Revenue growth stressed to {bear_g * 100:.1f}% (half of base rate under macro headwinds)",
            f"WACC elevated to {wacc * 1.25 * 100:.1f}% — higher risk premium for execution uncertainty",
            f"FCF {'compression assumed' if fcf_base > 0 else 'remains negative'}, "
            f"limiting ability to reinvest or return capital",
            f"EV/EBITDA multiple anchor at 80% of current market pricing",
            f"Sentiment modifier: {s_m * 100:+.1f}% (negative news headwind applied in bear case)",
        ]

    # ── Base Reasoning ─────────────────────────────────────────────────────
    if "Survival" in valuation_method:
        base_bullets = [
            f"Restructuring / government-support path: company muddles through but growth is minimal",
            f"P/S anchor at current market multiple ({fin.get('price_to_sales', 1):.1f}×) with 15% haircut for distress",
            f"Revenue of {cur_sym}{fin.get('total_revenue', 0) / 1e9:.1f}B provides floor for relative valuation",
            f"Base assumes no further equity dilution beyond current fundraising plans",
        ]
    else:
        base_bullets = [
            f"Revenue growth of {g_base * 100:.1f}% sustained over 7-year DCF horizon"
            + (
                f" (clamped from raw {rev_g_raw * 100:.1f}%)"
                if abs(rev_g_raw - g_base) > 0.02
                else ""
            ),
            f"WACC of {wacc * 100:.1f}% — risk-free {r_f_pct}, beta {beta:.2f}×, ERP 6.0%",
            f"ROIC-WACC spread: {spread * 100:.2f}% — "
            f"{'value-accretive capital allocation' if spread > 0 else 'slight capital efficiency drag'}",
            f"FCF yield: {fcf_yield:.1f}% on market cap — "
            f"{'strong' if fcf_yield > 5 else 'moderate' if fcf_yield > 2 else 'thin'} cash generation",
            f"ML conviction modifier: +{ml_growth_mod * 100:.2f}% growth boost "
            f"(driven by {top_drivers[0].split('(')[0].strip()})",
            f"Operating margin of {op_margin * 100:.1f}% | ROE of {roe * 100:.1f}%",
        ]

    # ── Bull Reasoning ─────────────────────────────────────────────────────
    if "Survival" in valuation_method:
        ps_exp = min(1.8, max(1.2, 2.0 - dtr * 0.1))
        bull_bullets = [
            f"Successful turnaround: P/S multiple expands {ps_exp:.1f}× vs current market pricing",
            f"Requires sustained ARPU/revenue growth + successful capital raises",
            f"Government or strategic investor support removes near-term liquidity risk",
            f"ML momentum signals ({top_drivers[0].split('(')[0].strip()}) provide tactical upside",
        ]
    else:
        bull_bullets = [
            f"Revenue growth of {bull_g * 100:.1f}% — upside scenario with strong execution & market share",
            f"WACC compressed to {wacc * 0.85 * 100:.1f}% as macro risk premium normalizes",
            f"EV/EBITDA multiple expansion to 1.25× current market pricing on re-rating catalyst",
            f"ML top drivers support momentum: "
            + ", ".join(d.split("(")[0].strip() for d in top_drivers[:2]),
            f"Terminal growth rate of 3.0% reflects long-run franchise value preservation",
        ]
        if scenarios["Bull"] > cur_p * 2.0:
            cagr = ((scenarios["Bull"] / cur_p) ** (1 / 7) - 1) * 100
            bull_bullets.append(
                f"⚠️ Implies {cagr:.1f}% CAGR over 7 years — requires sustained multiple expansion; "
                f"treat as a long-horizon sum-of-parts scenario, not a near-term target"
            )

    # ── Key Risks ──────────────────────────────────────────────────────────
    risks = []
    if dtr > 1.5:
        risks.append(
            f"Balance sheet stress: debt-to-revenue at {dtr:.1f}× limits financial flexibility"
        )
    if spread < 0:
        risks.append(
            f"ROIC ({roic * 100:.1f}%) below WACC ({wacc * 100:.1f}%) — capital allocation destroying value"
        )
    if beta > 1.3:
        risks.append(
            f"High beta ({beta:.2f}×) amplifies drawdown in risk-off or rate-hike environments"
        )
    if s_m < -0.02:
        risks.append("Negative news flow signals near-term sentiment headwinds")
    if hist_vol > 0.40:
        risks.append(
            f"High historical volatility ({hist_vol * 100:.0f}% annualized) — wide outcome distribution"
        )
    risks.append("Rising global interest rates expand WACC and compress terminal value")
    risks.append(
        "Execution risk on capex-heavy growth projects (Jio 5G, green energy, etc.)"
    )
    if fin.get("ebit", 0) < 0:
        risks.append(
            "Negative operating income — breakeven timeline is a key watch metric"
        )

    # ── Key Catalysts ──────────────────────────────────────────────────────
    catalysts = []
    if ml_growth_mod > 0.02:
        catalysts.append(
            f"Strong ML conviction ({ml_growth_mod * 100:.2f}%) from "
            f"{top_drivers[0].split('(')[0].strip()} signals fundamental momentum"
        )
    if s_m > 0.01:
        catalysts.append("Positive news sentiment supports near-term price action")
    if fcf_yield > 3:
        catalysts.append(
            f"FCF yield of {fcf_yield:.1f}% supports buybacks, dividends or debt paydown"
        )
    if spread > 0:
        catalysts.append(
            f"Positive ROIC-WACC spread ({spread * 100:.1f}%) confirms value creation at current capital base"
        )
    if roe > 0.15:
        catalysts.append(
            f"High ROE ({roe * 100:.1f}%) indicates efficient equity capital deployment"
        )
    catalysts.append(
        "Multiple re-rating catalyst: ROIC-WACC spread turning sustainably positive"
    )
    catalysts.append(
        "Sector tailwinds and domestic consumption growth supporting revenue base"
    )

    return {
        "methodology_rationale": path_desc,
        "bear_bullets": bear_bullets[:5],
        "base_bullets": base_bullets[:6],
        "bull_bullets": bull_bullets[:5],
        "key_risks": risks[:5],
        "key_catalysts": catalysts[:5],
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN NODE
# ─────────────────────────────────────────────────────────────────────────────


def advanced_range_valuation_node(state: QuantEngineState) -> QuantEngineState:
    """
    Computes ML-Hybrid valuation with:
      PATH A — ML-Adjusted 7-Year DCF (healthy companies)
      PATH B — Relative / Asset-Based (moderate distress)
      PATH C — Probability-Weighted Survival Model (deep distress)

    Additionally produces:
      - Scenario uncertainty ranges calibrated to historical volatility
      - Data-driven reasoning bullets per scenario
      - Model confidence score (0–100)
      - Key risks and catalysts
    """
    fin = state["raw_financials"]
    weights = state["feature_weights"]
    ticker = state["ticker"]
    s_m = fin.get("sentiment_modifier", 0.0)
    cluster = state.get("cluster_profile", "growth_tech")
    logging.info(f"Executing adaptive valuation for {ticker}...")

    # ── Capital Structure ─────────────────────────────────────────────────
    mc = fin["market_cap"]
    debt = fin["total_debt"]
    cash = fin["total_cash"]
    shares = fin["shares_outstanding"]
    total_capital = mc + debt if (mc + debt) > 0 else 1
    tax_rate = 0.25
    cur_p = fin["current_price"]
    is_india = ".NS" in ticker

    # ── Cost of Capital ───────────────────────────────────────────────────
    r_f = 0.07 if is_india else 0.04
    erp = 0.06
    beta = max(0.85 if is_india else 0.60, fin.get("beta", 1.0))
    r_e = r_f + (beta * erp)
    r_d = (fin["interest_expense"] / debt) if debt > 0 else r_f
    # growth_tech platforms (asset-light, long-duration cash flows) are over-penalised
    # by the blanket 10% EM floor. 8.5% still exceeds India's risk-free rate + a spread
    # but avoids artificial NPV destruction on far-future terminal cash flows.
    wacc_floor = (0.085 if cluster == "growth_tech" else 0.10) if is_india else 0.07
    wacc = max(
        wacc_floor,
        (mc / total_capital * r_e) + (debt / total_capital * r_d * (1 - tax_rate)),
    )

    # ── ROIC ──────────────────────────────────────────────────────────────
    book_equity = fin.get("book_value", 1.0) * shares
    inv_cap_book = book_equity + debt - cash
    if inv_cap_book <= 0:
        inv_cap_book = max(mc * 0.10, debt * 0.50, 1.0)
    roic = float(np.clip((fin["ebit"] * (1 - tax_rate)) / inv_cap_book, -0.50, 1.00))
    spread = roic - wacc

    # ── ML Attribution ────────────────────────────────────────────────────
    feature_map = {
        "Revenue_Growth": "Revenue Growth Rate",
        "Operating_Margin": "Operating Profit Margin",
        "ROE": "Return on Equity (ROE)",
        "PE_Forward": "Forward P/E Ratio",
        "EV_EBITDA": "EV/EBITDA Multiple",
        "Current_Ratio": "Liquidity (Current Ratio)",
        "RSI_14": "14-Day RSI (Momentum)",
        "Dist_MA50": "50-Day Trend (Short-term)",
        "Dist_MA200": "200-Day Trend (Long-term)",
        "MACD": "MACD Trend Strength",
        "Volatility": "Historical Volatility",
    }
    sorted_weights = sorted(weights.items(), key=lambda x: x[1], reverse=True)
    top_drivers = [
        f"{feature_map.get(k, k)} ({round(v * 100, 1)}%)" for k, v in sorted_weights[:3]
    ]
    conviction = (
        weights.get("Revenue_Growth", 0)
        + weights.get("ROE", 0)
        + weights.get("Operating_Margin", 0)
    )
    ml_growth_mod = float(np.clip(conviction * 0.4, 0, 0.04))

    # ── Historical Volatility (for uncertainty ranges) ────────────────────
    try:
        hist_vol = float(
            np.clip(fin["historical_df"]["Volatility"].iloc[-1], 0.10, 0.80)
        )
    except Exception:
        hist_vol = 0.30

    # ── Compute g_base for all paths (used in reasoning even when not in PATH A) ──
    # growth_tech ceiling raised to 0.55 to mirror the loosened ingestion clamp (0.65).
    # The 10pp haircut here provides the final DCF-stability guardrail while still
    # letting hyper-growth signals (Zomato, NVDA) flow meaningfully into valuations.
    g_base_upper = 0.55 if cluster == "growth_tech" else 0.35
    g_base = float(np.clip(fin["revenue_growth"] + ml_growth_mod, -0.20, g_base_upper))
    bear_g = (g_base * 0.50) if g_base >= 0 else (g_base * 1.40)
    bull_g = (g_base * 1.25) if g_base >= 0 else (g_base * 0.50)

    # ── FCF ───────────────────────────────────────────────────────────────
    ocf = fin["operating_cash_flow"]
    capex = fin["capex"]
    if capex == 0 and cluster in ["cyclical_distressed", "growth_tech"]:
        capex = ocf * 0.4

    fcf_base = ocf - capex

    # ── Path Selection ────────────────────────────────────────────────────
    is_distressed = ocf < 0 or cluster == "cyclical_distressed" or spread < -0.15

    scenarios = {}
    valuation_method = "ML-Adjusted DCF (Intrinsic)"

    if is_distressed:
        revenue = fin.get("total_revenue", 0)
        debt_to_rev = (debt / revenue) if revenue > 0 else 0
        bv_per_share = fin.get("book_value", 0.0)
        ps_ratio = fin.get("price_to_sales", 1.0)
        rev_per_share = revenue / shares if shares > 0 else 0

        # ── PATH C: Deep Distress ─────────────────────────────────────────
        if debt_to_rev > 3.0 or fin["ebit"] < 0:
            valuation_method = "Probability-Weighted Survival Model (Deep Distress)"

            ps_implied = rev_per_share * ps_ratio * (1 + ml_growth_mod)
            if ps_implied <= 0:
                ps_implied = cur_p

            p_survive, p_bankrupt = 0.35, 0.65
            liquidation = max(0.5, cur_p * 0.10)
            floor = (p_survive * ps_implied * 0.50) + (p_bankrupt * liquidation)

            target = ps_implied * 0.85

            bull_ps_exp = min(1.8, max(1.2, 2.0 - debt_to_rev * 0.1))
            ceiling = rev_per_share * (ps_ratio * bull_ps_exp) * (1 + ml_growth_mod * 2)

            scenarios = {"Bear": max(0.5, floor), "Base": target, "Bull": ceiling}

        # ── PATH B: Standard Turnaround ───────────────────────────────────
        else:
            valuation_method = "Relative & Asset-Based (Turnaround)"

            floor_bv = (bv_per_share * 0.50) if bv_per_share > 0 else (cur_p * 0.15)
            floor = max(floor_bv, cur_p * 0.15)
            target = rev_per_share * ps_ratio * (1 + ml_growth_mod)
            if target <= 0:
                target = cur_p * 0.80
            ceiling = target * 1.40
            scenarios = {"Bear": floor, "Base": target, "Bull": ceiling}

    else:
        # ── PATH A: ML-Adjusted 7-Year DCF ────────────────────────────────
        revenue = fin.get("total_revenue", 0)

        # Cluster-adaptive FCF margin cap:
        #   growth_tech: 30% ceiling — AAPL runs ~26% FCF margins; Zomato's operating
        #     leverage will push margins well above 15% at scale.
        #   All others: conservative 15% to prevent terminal-value explosion in
        #     capital-intensive or distressed structures.
        fcf_margin_cap = 0.30 if cluster == "growth_tech" else 0.15
        max_fcf_mc = mc * 0.12
        max_fcf_rev = revenue * fcf_margin_cap if revenue > 0 else max_fcf_mc
        max_fcf = min(max_fcf_mc, max_fcf_rev) if revenue > 0 else max_fcf_mc

        # ── FCFF (Free Cash Flow to Firm) ─────────────────────────────────
        # FCFF = OCF + Interest×(1−tax) − CapEx
        # Discounting FCFF at WACC yields Enterprise Value; subtract net debt
        # afterwards to reach Intrinsic Equity Value.
        # The previous code used FCFE (OCF − CapEx) but then ALSO subtracted
        # net debt at the end — double-penalising equity holders, especially
        # for leveraged companies where interest is a non-trivial add-back.
        int_expense_val = fin.get("interest_expense", 0)
        fcff_base = ocf + (int_expense_val * (1 - tax_rate)) - capex

        if abs(fcff_base) > max_fcf and mc > 0:
            fcff_base = float(np.sign(fcff_base) * max_fcf)

        scenario_params = {
            "Bear": {"g": bear_g + min(s_m, 0), "W": wacc * 1.25, "t_g": 0.015},
            "Base": {"g": g_base + (s_m * 0.2), "W": wacc, "t_g": 0.025},
            "Bull": {"g": bull_g + max(s_m, 0), "W": wacc * 0.85, "t_g": 0.030},
        }

        DCF_YEARS = 7
        for name, p in scenario_params.items():
            g, W, t_g = p["g"], p["W"], p["t_g"]
            if W <= t_g:
                W = t_g + 0.02
            pv_fcff = 0.0
            curr_fcff = float(fcff_base)
            for t in range(1, DCF_YEARS + 1):
                curr_fcff *= 1 + g
                pv_fcff += curr_fcff / ((1 + W) ** t)
            tv = (curr_fcff * (1 + t_g)) / (W - t_g)
            pv_tv = tv / ((1 + W) ** DCF_YEARS)
            # EV = PV of FCFFs + PV of Terminal Value
            # Equity Value = EV − Net Debt
            ent_val = pv_fcff + pv_tv
            eq_val = ent_val - (debt - cash)
            scenarios[name] = max(0.0, eq_val / shares if shares > 0 else 0)

    floor, target, ceiling = scenarios["Bear"], scenarios["Base"], scenarios["Bull"]

    # ── Relative-Value Anchor ─────────────────────────────────────────────
    # growth_tech: blend EV/EBITDA-implied price with P/S-implied price.
    #   Asset-light platforms (Zomato, early AAPL era) have compressed EBITDA while
    #   revenue and market-share dominate investor sentiment — P/S anchors capture this.
    # All other clusters: standard EV/EBITDA anchor only.
    try:
        ebitda_val = fin["ebit"] / 0.75  # reverse D&A haircut to approximate EBITDA
        ev_mult = fin.get("ev_ebitda", 0)
        ps_ratio = fin.get("price_to_sales", 0)
        revenue = fin.get("total_revenue", 0)

        if (
            cluster == "growth_tech"
            and ps_ratio
            and ps_ratio > 0
            and revenue > 0
            and shares > 0
        ):
            ps_implied_price = (revenue / shares) * ps_ratio
            if ebitda_val > 0 and ev_mult and ev_mult > 0:
                # 50 / 50 blend of EV/EBITDA and P/S anchors
                ev_implied_equity = max(0.0, ebitda_val * ev_mult - debt + cash)
                ev_implied_price = ev_implied_equity / shares
                anchor_price = 0.50 * ev_implied_price + 0.50 * ps_implied_price
            else:
                # Pure P/S when EBITDA is negative or unavailable (early-stage platforms)
                anchor_price = ps_implied_price
            anchor_price = float(np.clip(anchor_price, cur_p * 0.10, cur_p * 10.0))
            # growth_tech: 60% DCF intrinsic / 40% market observable
            floor = 0.60 * floor + 0.40 * (anchor_price * 0.80)
            target = 0.60 * target + 0.40 * anchor_price
            ceiling = 0.60 * ceiling + 0.40 * (anchor_price * 1.25)

        elif ebitda_val > 0 and ev_mult and ev_mult > 0:
            # Standard EV/EBITDA-only anchor for cyclical / financials
            implied_ev = ebitda_val * ev_mult
            implied_equity = max(0.0, implied_ev - debt + cash)
            anchor_price = float(
                np.clip(
                    implied_equity / shares if shares > 0 else cur_p,
                    cur_p * 0.10,
                    cur_p * 8.0,
                )
            )
            floor = 0.55 * floor + 0.45 * (anchor_price * 0.80)
            target = 0.55 * target + 0.45 * anchor_price
            ceiling = 0.55 * ceiling + 0.45 * (anchor_price * 1.25)
    except Exception:
        pass

    # ── Scenario Uncertainty Ranges ───────────────────────────────────────
    scenario_ranges = {
        "Bear": _make_range(floor, hist_vol, "Bear"),
        "Base": _make_range(target, hist_vol, "Base"),
        "Bull": _make_range(ceiling, hist_vol, "Bull"),
    }

    # ── Returns & Risk-Reward ─────────────────────────────────────────────
    downside = (floor - cur_p) / cur_p if cur_p > 0 else 0
    upside = (ceiling - cur_p) / cur_p if cur_p > 0 else 0
    if downside >= 0:
        rr_ratio = "Positive Momentum (No Downside Floor)"
    elif upside <= 0:
        # Both bear and bull targets are below current price — broken upside signal
        rr_ratio = "Negative Horizon / Asymmetric Downside"
    else:
        rr_ratio = round(upside / abs(downside), 2)

    # ── Model Confidence ──────────────────────────────────────────────────
    model_confidence, data_quality_notes = _compute_confidence(
        fin, g_base, cluster, fcf_base
    )

    # ── Reasoning ─────────────────────────────────────────────────────────
    reasoning = _generate_reasoning(
        ticker=ticker,
        cur_p=cur_p,
        is_india=is_india,
        fin=fin,
        cluster=cluster,
        valuation_method=valuation_method,
        is_distressed=is_distressed,
        wacc=wacc,
        r_e=r_e,
        beta=beta,
        roic=roic,
        spread=spread,
        fcf_base=fcf_base,
        g_base=g_base,
        bear_g=bear_g,
        bull_g=bull_g,
        ml_growth_mod=ml_growth_mod,
        s_m=s_m,
        top_drivers=top_drivers,
        scenarios={"Bear": floor, "Base": target, "Bull": ceiling},
        hist_vol=hist_vol,
        mc=mc,
    )

    # ── Dashboard ─────────────────────────────────────────────────────────
    dashboard = {
        "Entity": ticker,
        "Current_Price": round(cur_p, 2),
        "WACC": f"{round(wacc * 100, 2)}%",
        "ROIC_WACC_Spread": f"{round(spread * 100, 2)}%",
        "ML_Conviction_Growth_Mod": f"+{round(ml_growth_mod * 100, 2)}%",
        "Top_ML_Drivers": top_drivers,
        "Valuation_Method": valuation_method,
        "Cluster": cluster,
        "Model_Confidence": model_confidence,
        "Range_Matrix": {
            "Bear": round(floor, 2),
            "Base": round(target, 2),
            "Bull": round(ceiling, 2),
        },
        "Scenario_Ranges": scenario_ranges,
        "Risk_Reward": {
            "Downside": f"{round(downside * 100, 2)}%",
            "Upside": f"{round(upside * 100, 2)}%",
            "Ratio": rr_ratio,
        },
    }

    valuation_reasoning = {
        "methodology_rationale": reasoning["methodology_rationale"],
        "bear_bullets": reasoning["bear_bullets"],
        "base_bullets": reasoning["base_bullets"],
        "bull_bullets": reasoning["bull_bullets"],
        "key_risks": reasoning["key_risks"],
        "key_catalysts": reasoning["key_catalysts"],
        "data_quality_notes": data_quality_notes,
    }

    return {
        "valuation_dashboard": dashboard,
        "valuation_reasoning": valuation_reasoning,
    }
