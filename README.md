# 📈 Autonomous Quantitative Equity Valuation Engine

An enterprise-grade, hybrid machine learning and advanced financial orchestration pipeline built with **LangGraph** and **Streamlit**. This system implements an adaptive multi-path financial appraisal workflow that blends real-time market instrumentation, VADER Natural Language Processing (NLP) sentiment modifiers, and a Random Forest conviction optimizer to produce calibrated intrinsic value ranges across three distinct corporate risk regimes.

Unlike static traditional spreadsheets, this application dynamically restructures its core mathematical valuation engine based on the underlying corporate solvency, leverage profile, and operational health of the asset under evaluation.

---

## 🏗 Architecture Overview

The system architecture is engineered as a deterministic state machine powered by **LangGraph**. State transformations are safely tracked across a standardized state container (`QuantEngineState`), ensuring predictable data flow through isolated operational nodes.

```
  [START] ──> Data Ingestion Node ──> Sector Router Node
                                             │
  [END] <── Advanced Valuation Node <── ML Weight Node <── NLP Sentiment Node

```

### 🔁 The LangGraph Pipeline

1. **`data_ingestion` (Data Ingestion Node)**: Downloads 2 years of rolling daily market series data and corporate fundamentals via `yfinance`. Computes explicit rolling indicators (14-Day RSI, 50-Day and 200-Day moving averages, MACD momentum, and rolling 21-day annualized volatility). Concurrently tracks global financial news feeds via the Google News RSS protocol.
2. **`sector_router` (Sector Router Node)**: Analyzes financial distress metrics including Debt-to-Revenue ratios, Debt-to-Market-Cap coverage bounds, and Interest Coverage Ratios (ICR) to route the asset into a specific financial risk tier (`growth_tech`, `financials`, or `cyclical_distressed`).
3. **`nlp_sentiment` (NLP Sentiment Node)**: Processes incoming headlines using the VADER lexicon. It maps the aggregated compound score to derive an asymmetric growth modifier between $\pm10\%$ applied directly to terminal growth assumptions.
4. **`ml_weight_optimizer` (ML Weight Node)**: Fits an ensemble `RandomForestRegressor` on synthetic permutations of technical features against rolling 63-day forward equity returns to quantify market feature importance and dynamic parameter attribution.
5. **`advanced_range_valuation` (Advanced Valuation Node)**: Runs the adaptive mathematical framework, checks constraints against a trailing EV/EBITDA market observable anchor (55/45 blend), and calculates parametric scenario metrics across Bear, Base, and Bull bounds.

---

## 🤖 Dynamic Valuation Archetypes (Paths A, B, & C)

The application resolves standard financial models' inability to value distressed or cyclical entities by adaptively altering its algorithmic approach:

### 📗 Path A: ML-Adjusted 7-Year Intrinsic DCF

* **Target Audience**: Standard healthy enterprises characterized by positive operating cash flows and structured debt leverage bounds.
* **Mechanism**: Maps a multi-stage Discounted Free Cash Flow (DCF) schedule bounded by a maximum 15% revenue FCF safety ceiling to limit hyper-growth distortions. Free cash flows are discounted against a dynamically generated Weighted Average Cost of Capital (WACC), which factors in localized risk-free adjustments ($7\%$ for Indian equities via `.NS` tokens, $4\%$ for standard international equities).

### 📙 Path B: Relative Turnaround & Asset-Based Appraisal

* **Target Audience**: Corporate profiles exhibiting moderate operational distress (negative cash flow regimes or severe value-destructive ROIC-WACC spreads below $-15\%$).
* **Mechanism**: Shifts weight away from unstable multi-year forward projections onto structural book-value floors, asset-backed equity safety buffers, and dynamic revenue-multiple trailing expansions.

### 📕 Path C: Probability-Weighted Binary Survival Framework

* **Target Audience**: Deep distress configurations indicating highly speculative existential realities (e.g., negative EBIT matched with extreme Debt-to-Revenue profiles exceeding $3\times$).
* **Mechanism**: Bypasses traditional steady-state assumptions to handle binary survival probabilities ($35\%$ restructuring/turnaround capability with sharp asset hair-cuts vs $65\%$ distressed equity liquidation scenarios anchored down to $10\%$ of current equity valuation bounds).

---

## 🛠 Strategic Code Patches & Data Quality Protections

Production financial pipelines require explicit data safety guardrails due to inconsistencies in external data providers. The following critical data-handling strategies are implemented in this package:

* **YFinance Scaling & Capital Bug Corrections**:
```python
# Ingestion handles scaling bugs by deriving structural shares directly from structural boundaries
shares_out = (market_cap / current_price if market_cap > 0 else (info.get("sharesOutstanding") or 1))

```


* **EBIT vs EBITDA Structural Deflation Protection**:
```python
# Validates absolute operatingIncome (True EBIT) to separate depreciation distortions
ebitda_raw = info.get("ebitda", 0)
ebit = info.get("operatingIncome", 0)
if ebit == 0 and ebitda_raw:
    ebit = ebitda_raw * 0.75  # Structural D&A haircut projection

```


* **Absurd Target Compounding Bounds**:
```python
# Clamps hyper-growth signals to eliminate mathematical expansion feedback loops
rev_growth = float(np.clip(info.get("revenueGrowth", 0.05), -0.25, 0.40))

```



---

## 📈 Parametric Volatility Calibration

Uncertainty ranges are not hardcoded arbitrary values. They represent **asymmetric outcome distributions** mathematically scaled to a 1-year historical price volatility calculation ($\pm1\sigma$ uncertainty bounds):

* **Bear Scenario**: Biased toward wide downside tails to capture immediate black-swan or corporate liquidity-drawdown risks, matched with tight upside caps.
* **Base Scenario**: Perfectly symmetric uncertainty bands.
* **Bull Scenario**: Tighter downside bounds reflecting fundamental momentum protection, matched with wide upside multi-variable expansion optionality.

---

## ⚙️ Installation & Execution

### Prerequisites

Ensure your local environment runs Python $\ge 3.11$.

### 1. Clone & Initialize Environment

```bash
git clone https://github.com/your-repo/smp.git
cd smp
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate

```

### 2. Install Engine Dependencies

```bash
pip install -r requirements.txt

```

The application relies on the following standard libraries:

* `streamlit` & `plotly` (Responsive Web Interfaces & Visualization Suite)
* `langgraph` (Orchestrated Multi-Node Graph Architecture)
* `yfinance` & `pandas` & `numpy` (Financial Data Operations)
* `scikit-learn` (Ensemble Random Forest Engine)
* `vaderSentiment` (Lexicon NLP Processing Architecture)

### 3. Launch the Application Suite

```bash
streamlit run app.py

```

---

## 📂 Project Directory Topography

```
├── app.py                 # Streamlit Core Execution Sandbox & Presentation Layout
├── requirements.txt       # Production Dependencies Configuration file
└── engine/                # Core Quantitative Computation Architecture Engine
    ├── __init__.py        
    ├── graph.py           # LangGraph State Machine Architecture & Edge Compilation
    ├── state.py           # Standard State Variable Structs (TypedDict Declarations)
    └── nodes/             # Isolated Operational Pipeline Graph Blocks
        ├── __init__.py    
        ├── ingestion.py   # Data Gathering Pipeline & Technical Variable Generation
        ├── router.py      # Solvency-Based Sector Routing & Risk Assessment Node
        ├── sentiment.py   # VADER NLP Headline Analytical Processing Engine
        ├── ml_weight.py   # RandomForest Parameter Importance Weight Generator
        └── valuation.py   # Multi-Path Scenario Ranges Engine (Paths A, B, C)

```

---

## 📋 Operational Disclaimer

Outputs generated by this engine are **intrinsic asset fair-value estimations derived over a 7-year forward analytical horizon**, and under no circumstances represent short-term (12-month) tactical price targets or direct advisory actions. Equity parameters can change rapidly under macro structural disruptions or black-swan financial conditions. Always perform independent capital auditing before executing real market allocations.
