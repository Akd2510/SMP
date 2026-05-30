import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from engine.graph import compile_quant_engine

# ─────────────────────────────────────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Autonomous Quant Engine",
    layout="wide",
    page_icon="📈",
)

st.title("📈 Autonomous Quantitative Equity Valuation")
st.caption(
    "ML-Hybrid engine: 7-Year Intrinsic DCF × EV/EBITDA Anchor × Sentiment · "
    "Outputs are fair-value estimates, not 12-month price targets."
)
st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def fmt(val: float, decimals: int = 2) -> str:
    """Format a number with comma separators."""
    return f"{val:,.{decimals}f}"


def confidence_color(score: int) -> str:
    if score >= 75:
        return "🟢"
    elif score >= 50:
        return "🟡"
    return "🔴"


def scenario_badge(label: str) -> str:
    icons = {"Bear": "🔴", "Base": "🟡", "Bull": "🟢"}
    return icons.get(label, "")


def render_scenario_table(dash: dict, cur_p: float, sym: str) -> None:
    """Render the enriched scenario range table."""
    rm = dash["Range_Matrix"]
    rr = dash["Risk_Reward"]
    ranges = dash.get("Scenario_Ranges", {})

    rows = []
    for label, mid_key, ret_key in [
        ("Bear", "Bear", "Downside"),
        ("Base", "Base", None),
        ("Bull", "Bull", "Upside"),
    ]:
        mid = rm[label]
        ret = rr.get(ret_key, "0.0%") if ret_key else "—"
        if label == "Base":
            ret = f"{((mid - cur_p) / cur_p) * 100:.2f}%" if cur_p > 0 else "0.00%"

        rng = ranges.get(label, {})
        low = rng.get("low", mid)
        high = rng.get("high", mid)
        rows.append(
            {
                "": f"{scenario_badge(label)} {label}",
                "Range Low": f"{sym}{fmt(low)}",
                "◀ Target ▶": f"{sym}{fmt(mid)}",
                "Range High": f"{sym}{fmt(high)}",
                "vs Current": ret,
            }
        )

    df = pd.DataFrame(rows).set_index("")
    st.table(df)


def render_reasoning_expander(label: str, bullets: list, icon: str) -> None:
    with st.expander(f"{icon} {label} Case — Why this price?", expanded=False):
        for b in bullets:
            st.markdown(f"- {b}")


# ─────────────────────────────────────────────────────────────────────────────
# Engine
# ─────────────────────────────────────────────────────────────────────────────


@st.cache_resource
def get_engine():
    return compile_quant_engine()


engine = get_engine()

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🔍 Analysis Parameters")
    ticker = (
        st.text_input(
            "Ticker Symbol", value="AAPL", placeholder="e.g. AAPL, RELIANCE.NS"
        )
        .strip()
        .upper()
    )
    run_button = st.button("▶ Run Valuation", use_container_width=True)

    st.markdown("---")
    st.caption(
        "**Supported:** US equities (NYSE/NASDAQ) and Indian equities (.NS suffix for NSE). "
        "Data sourced from Yahoo Finance + Google News RSS."
    )
    st.caption(
        "**Methodology:** 7-year ML-adjusted DCF blended with EV/EBITDA market anchor. "
        "Deep-distress stocks use a probability-weighted survival model."
    )

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if run_button and ticker:
    with st.spinner(
        f"🔄 Analysing {ticker} — ingesting data, running ML weights, computing valuation..."
    ):
        try:
            result = engine.invoke({"ticker": ticker})

            dash = result["valuation_dashboard"]
            reasoning = result.get("valuation_reasoning", {})
            cur_p = dash["Current_Price"]
            is_india = ".NS" in ticker
            sym = "₹" if is_india else "$"
            conf = dash.get("Model_Confidence", 70)
            cluster = dash.get("Cluster", "—")

            col1, col2 = st.columns([1.55, 1])

            # ─────────────────────────────────────────────────────────────
            # LEFT COLUMN
            # ─────────────────────────────────────────────────────────────
            with col1:
                # ── Top Metrics Row ───────────────────────────────────────
                st.subheader("📊 Valuation Dashboard")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Current Price", f"{sym}{fmt(cur_p)}")
                m2.metric("WACC", dash["WACC"])
                m3.metric("Spread (ROIC−WACC)", dash["ROIC_WACC_Spread"])
                m4.metric(
                    "Model Confidence",
                    f"{confidence_color(conf)} {conf}/100",
                )

                # ── Methodology strip ─────────────────────────────────────
                st.markdown(
                    f"**Methodology:** {dash['Valuation_Method']} &nbsp;|&nbsp; "
                    f"**Cluster:** `{cluster}` &nbsp;|&nbsp; "
                    f"**DCF Horizon:** 7 Years"
                )

                # ── Data Quality Warnings ─────────────────────────────────
                dq_notes = reasoning.get("data_quality_notes", [])
                if dq_notes:
                    with st.expander(
                        f"⚠️ {len(dq_notes)} Data Quality Note(s) — click to review",
                        expanded=False,
                    ):
                        for note in dq_notes:
                            st.warning(note)

                # ── ML Attribution ────────────────────────────────────────
                st.info(f"**Top ML Drivers:** {', '.join(dash['Top_ML_Drivers'])}")
                st.success(
                    f"**ML Conviction Growth Modifier:** {dash['ML_Conviction_Growth_Mod']}"
                )

                # ── Methodology Rationale ─────────────────────────────────
                rationale = reasoning.get("methodology_rationale", "")
                if rationale:
                    with st.expander("📋 Methodology Rationale", expanded=False):
                        st.write(rationale)

                st.markdown("---")

                # ── Scenario Range Table ──────────────────────────────────
                st.markdown("#### 📐 Parametric Scenario Analysis")
                st.caption(
                    "Range Low / High represent ±1σ uncertainty bands calibrated to "
                    "historical price volatility. Target = central intrinsic estimate."
                )
                render_scenario_table(dash, cur_p, sym)

                rr = dash["Risk_Reward"]
                c_rr, c_down, c_up = st.columns(3)
                c_rr.metric("Risk-Reward Ratio", rr["Ratio"])
                c_down.metric("Bear Downside", rr["Downside"])
                c_up.metric("Bull Upside", rr["Upside"])

                st.markdown("---")

                # ── Per-Scenario Reasoning ────────────────────────────────
                st.markdown("#### 🧠 Scenario Reasoning")
                render_reasoning_expander(
                    "Bear", reasoning.get("bear_bullets", []), "🔴"
                )
                render_reasoning_expander(
                    "Base", reasoning.get("base_bullets", []), "🟡"
                )
                render_reasoning_expander(
                    "Bull", reasoning.get("bull_bullets", []), "🟢"
                )

                st.markdown("---")

                # ── Risks & Catalysts ─────────────────────────────────────
                st.markdown("#### ⚖️ Risk / Catalyst Balance")
                r_col, c_col = st.columns(2)
                with r_col:
                    st.markdown("**⚠️ Key Risks**")
                    for r in reasoning.get("key_risks", []):
                        st.markdown(f"- {r}")
                with c_col:
                    st.markdown("**🚀 Key Catalysts**")
                    for c in reasoning.get("key_catalysts", []):
                        st.markdown(f"- {c}")

                st.markdown("---")

                # ── Historical Price Chart ────────────────────────────────
                st.subheader("📉 Historical Performance")
                df_hist = result["chart_data"]
                fig = go.Figure()

                fig.add_trace(
                    go.Scatter(
                        x=df_hist["Date"],
                        y=df_hist["Close"],
                        name="Close Price",
                        line=dict(color="#1f77b4", width=2),
                    )
                )

                # Scenario target lines
                rm = dash["Range_Matrix"]
                for label, color, price in [
                    ("Bear Target", "red", rm["Bear"]),
                    ("Base Target", "orange", rm["Base"]),
                    ("Bull Target", "green", rm["Bull"]),
                ]:
                    fig.add_hline(
                        y=price,
                        line_dash="dash",
                        line_color=color,
                        annotation_text=f"{label}: {sym}{fmt(price)}",
                        annotation_position="right",
                    )

                # 52W markers
                high_52w = result["company_info"].get("52w_high")
                low_52w = result["company_info"].get("52w_low")
                if high_52w:
                    fig.add_hline(
                        y=high_52w,
                        line_dash="dot",
                        line_color="rgba(0,200,0,0.5)",
                        annotation_text="52W High",
                    )
                if low_52w:
                    fig.add_hline(
                        y=low_52w,
                        line_dash="dot",
                        line_color="rgba(200,0,0,0.5)",
                        annotation_text="52W Low",
                    )

                fig.update_layout(
                    height=420,
                    margin=dict(l=0, r=60, t=20, b=0),
                    template="plotly_white",
                    legend=dict(orientation="h"),
                )
                st.plotly_chart(fig, use_container_width=True)

            # ─────────────────────────────────────────────────────────────
            # RIGHT COLUMN
            # ─────────────────────────────────────────────────────────────
            with col2:
                # ── Company Profile ───────────────────────────────────────
                st.subheader("🏢 Company Profile")
                info = result["company_info"]
                st.markdown(f"**Name:** {info['name']}")
                st.markdown(
                    f"**Sector:** {info['sector']} &nbsp;|&nbsp; **Industry:** {info['industry']}"
                )
                if info.get("website") and info["website"] != "N/A":
                    st.markdown(f"**Website:** [{info['website']}]({info['website']})")

                hi, lo = info.get("52w_high"), info.get("52w_low")
                if hi and lo and cur_p:
                    position = (cur_p - lo) / (hi - lo) * 100 if hi != lo else 50
                    st.markdown(
                        f"**52W Range:** {sym}{fmt(lo)} — {sym}{fmt(hi)} "
                        f"*(current at {position:.0f}th percentile)*"
                    )

                with st.expander("Business Summary", expanded=True):
                    st.write(info.get("summary", "No summary available."))

                # ── News Feed ─────────────────────────────────────────────
                st.subheader("📰 Latest News")
                news_items = result.get("news", [])
                if not news_items:
                    st.warning("No recent news found.")
                for item in news_items[:5]:
                    title = item.get("title", "No Title")
                    link = item.get("link", "#")
                    publisher = item.get("publisher", "Unknown")
                    published = item.get("published", "")
                    clean = title.split(" - ")[0] if " - " in title else title

                    st.markdown(f"**[{clean}]({link})**")
                    st.caption(f"{publisher} · {published}")
                    st.markdown("---")

        except Exception as e:
            st.error(f"Analysis failed for **{ticker}**: {e}")
            st.exception(e)

else:
    st.info(
        "Enter a stock ticker in the sidebar and click **▶ Run Valuation** to begin."
    )
    st.markdown("""
    ### How it works
    1. **Data Ingestion** — Downloads 2 years of price history + fundamentals via yfinance, news via Google News RSS
    2. **Sector Routing** — Classifies the stock into `growth_tech`, `cyclical_distressed`, or `financials` based on leverage, coverage ratio, and sector
    3. **NLP Sentiment** — VADER analysis on latest headlines produces a ±10% growth modifier
    4. **ML Weight Optimizer** — Random Forest on 11 technical + fundamental features; feature importances used as conviction score
    5. **Adaptive Valuation** — One of three paths based on financial health:
       - 📗 **PATH A**: 7-year ML-adjusted DCF × EV/EBITDA anchor (healthy companies)
       - 📙 **PATH B**: P/S and asset-based relative valuation (moderate distress)
       - 📕 **PATH C**: Probability-weighted survival model (deep distress, e.g. IDEA.NS)
    6. **Uncertainty Ranges** — ±1σ bands around each scenario target, calibrated to historical volatility
    """)
