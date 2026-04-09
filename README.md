# AQWMS — AI Quant Wealth Management System

An end-to-end quantitative portfolio management system that combines machine learning
forecasting, Hidden Markov Model regime detection, mean-variance optimization, and
event-driven backtesting — served through a Streamlit dashboard.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Streamlit Dashboard                       │
│  Onboarding │ Portfolio │ Performance │ Risk │ Explainability    │
└──────────────────────────────┬──────────────────────────────────┘
                               │
                    ┌──────────▼──────────┐
                    │  pipeline/           │
                    │  orchestrator.py     │  ← run_full_pipeline()
                    └──────────┬──────────┘
          ┌───────────┬────────┴──────────┬────────────┐
          │           │                   │            │
    ┌─────▼─────┐ ┌───▼────┐  ┌──────────▼──┐  ┌─────▼──────┐
    │  data/    │ │regime/ │  │forecasting/ │  │optimizer/  │
    │  fetch    │ │hmm_    │  │linear       │  │mean_       │
    │  features │ │detector│  │tree_models  │  │variance    │
    │  loader   │ └───┬────┘  │trainer      │  │constraints │
    └─────┬─────┘     │       └──────┬──────┘  └─────┬──────┘
          │           │              │                │
    ┌─────▼───────────▼──────────────▼────────────────▼──────┐
    │                   PostgreSQL (aqwms DB)                  │
    │   prices │ features │ user_profiles │ model_registry     │
    └──────────────────────────┬─────────────────────────────┘
                               │
              ┌────────────────┴─────────────────┐
              │          backtesting/             │
              │  engine.py  rebalancer.py         │
              │  benchmark.py                     │
              └────────────────┬─────────────────┘
                               │
              ┌────────────────┴─────────────────┐
              │  risk/  │  explainability/         │
              │  metrics │  shap_explainer          │
              │  stress_test                       │
              └───────────────────────────────────┘
```

---

## Quickstart

### 1. Clone and set up environment

```bash
git clone <repo-url>
cd aqwms
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
# Edit .env and set your DATABASE_URL:
# DATABASE_URL=postgresql://<user>@localhost:5432/aqwms
```

### 3. Initialise the database

```bash
# Create the aqwms database (if it doesn't exist)
createdb aqwms

# Run schema migrations
python -c "from db.db import init_db; init_db(); print('DB initialised')"
```

### 4. Fetch market data

```bash
# Fetch and store adjusted close prices + compute features
python data/fetch.py --tickers SPY AAPL MSFT --start 2018-01-01 --end 2024-12-31
python data/features.py --tickers SPY AAPL MSFT
```

### 5. Train forecasting models

```bash
python forecasting/trainer.py --tickers SPY AAPL MSFT --model xgboost
```

### 6. Run the full pipeline

```bash
python pipeline/orchestrator.py --run-demo
# or with custom args:
python pipeline/orchestrator.py --tickers SPY AAPL MSFT --start 2018-01-01 --end 2023-12-31 --model xgboost
```

### 7. Launch the dashboard

```bash
streamlit run app/streamlit_app.py
# Open http://localhost:8501
```

---

## Module Descriptions

### `db/`

| File | Purpose | Key Functions |
|------|---------|---------------|
| `db.py` | DB engine and session management | `get_engine()`, `get_session()`, `init_db()` |
| `schema.sql` | Table definitions (6 tables) | prices, features, user_profiles, portfolios, backtest_results, model_registry |

**`get_session()`** — context manager that commits on success, rolls back on exception.

---

### `data/`

| File | Input | Output |
|------|-------|--------|
| `fetch.py` | tickers, start, end | Long-format prices DataFrame; upserts to `prices` table |
| `features.py` | ticker, prices DataFrame | Feature DataFrame (return_1d, vol_20d, sma_20, ema_50, rsi_14, momentum_12_1) |
| `loader.py` | tickers, date range | `load_prices()` → long DF; `load_adj_close_matrix()` → wide (date × ticker) DF |

```bash
# CLI examples
python data/fetch.py --tickers SPY AAPL --start 2020-01-01 --end 2024-12-31
python data/features.py --tickers SPY AAPL
```

---

### `profiler/`

| File | Input | Output |
|------|-------|--------|
| `risk.py` | `UserProfile` dataclass | `compute_risk_score()` → float [0,1]; `map_to_lambda()` → float [0.5, 10.0] |

**`UserProfile`** fields: `age`, `income`, `horizon`, `goal` (preservation/income/balanced/growth), `risk_tolerance` (1–10).

**Risk score formula** (weighted composite):
```
score = 0.25*age_norm + 0.20*income_norm + 0.25*horizon_norm
      + 0.10*goal_norm + 0.20*tolerance_norm
```

**Lambda mapping**: `λ = 10.0 - score × 9.5` — higher risk tolerance → lower λ → less variance penalty.

---

### `optimizer/`

| File | Input | Output |
|------|-------|--------|
| `mean_variance.py` | expected_returns dict, cov DataFrame, λ, max_weight | `dict[ticker, weight]` or `None` |
| `constraints.py` | cvxpy variable, n assets, max_weight | list of cvxpy constraints |

**Three optimizers:**
- `optimize(mu, cov, lambda_)` — MVO: maximise `w'μ - (λ/2)w'Σw`
- `max_sharpe(mu, cov, rf)` — Markowitz transform; maximises Sharpe ratio
- `min_volatility(cov)` — minimises portfolio variance

**Auto-floor**: `max_weight` is floored to `1/n` to prevent infeasibility with tight caps.

---

### `forecasting/`

| File | Purpose |
|------|---------|
| `base_model.py` | `BaseForecaster` ABC with `_align_X()` for feature subset handling |
| `linear.py` | `LinearForecaster` (Ridge + StandardScaler) |
| `tree_models.py` | `RandomForestForecaster`, `XGBoostForecaster` |
| `validation.py` | `walk_forward_cv()` — expanding window, strict no-lookahead |
| `trainer.py` | `load_or_train()`, `train_ticker()`, `prepare_xy()`, model registry logging |

**No-lookahead guarantee**: test window `[train_end, train_end+step)` — test indices never in training set.

**Features used**: `return_1d`, `vol_20d`, `sma_20`, `ema_50`, `rsi_14`, `momentum_12_1`

**Target**: next-period log return (`return_1d` shifted by −1)

```bash
python forecasting/trainer.py --tickers SPY AAPL --model all
python forecasting/trainer.py --tickers SPY --model xgboost --n-splits 5
```

---

### `regime/`

| File | Input | Output |
|------|-------|--------|
| `hmm_detector.py` | returns (ndarray / Series / DataFrame) | fitted `GaussianHMM`; regime labels: `bull`, `bear`, `high_vol` |

**Labelling**: highest mean state → bull; lowest mean → bear; remaining → high_vol.

```bash
python regime/hmm_detector.py --ticker SPY --start 2015-01-01
```

---

### `explainability/`

| File | Input | Output |
|------|-------|--------|
| `shap_explainer.py` | fitted model, X DataFrame, background | SHAP values DataFrame per feature |

- `explain_forecast(model, X, background)` → SHAP DataFrame
- `explain_portfolio(weights, expected_returns, cov)` → return + risk contribution dicts
- Auto-selects explainer: TreeExplainer (RF/XGB), LinearExplainer (Ridge), KernelExplainer (fallback)

---

### `risk/`

| File | Input | Output |
|------|-------|--------|
| `metrics.py` | daily returns Series | `full_risk_report()` dict with 12 keys |
| `stress_test.py` | weights dict, prices DataFrame | scenario returns, total return, drawdown |

**`full_risk_report()` keys**: `volatility`, `sharpe`, `sortino`, `max_drawdown`, `cagr`, `var_95`, `var_99`, `var_95_hist`, `cvar_95`, `cvar_99`, `win_rate`, `n_days`

**Invariant**: `CVaR ≤ VaR` at same confidence level (Expected Shortfall is always worse than VaR).

**Scenarios**: `gfc2008` (Sep 2008–Mar 2009), `covid2020` (Feb–Mar 2020), `dotcom` (Mar 2000–Oct 2002), `custom`

---

### `backtesting/`

| File | Purpose |
|------|---------|
| `engine.py` | `BacktestEngine` — event-driven daily backtester; holdings tracked in shares |
| `rebalancer.py` | `CalendarRebalancer` (weekly/monthly/quarterly), `ThresholdRebalancer`, `RegimeRebalancer` |
| `benchmark.py` | `run_benchmark()` → `BenchmarkResult`; `compare_to_benchmark()` → α, β, correlation |

**`BacktestEngine.run(weights_schedule)`**:
- `portfolio_values.iloc[0]` == `initial_capital` exactly (pre-trade NAV)
- Tx cost = `|Δshares × price| × tx_cost_bps / 10000` per leg
- Holdings drift between rebalances (no forced daily rebalancing)

---

### `pipeline/`

| File | Input | Output |
|------|-------|--------|
| `orchestrator.py` | `UserProfile`, tickers, dates, model_type | `PipelineResult` dataclass |

**`PipelineResult`** fields: `weights`, `backtest`, `risk_report`, `shap`, `regime`, `tickers`, `start_date`, `end_date`, `model_type`, `lambda_base`, `lambda_used`, `regime_multiplier`, `benchmark`, `expected_returns`, `run_timestamp`

**Lambda regime adjustment**:
| Regime | Multiplier |
|--------|-----------|
| bull | ×1.0 |
| bear | ×1.5 |
| high_vol | ×2.0 |

---

### `app/`

```
app/
├── streamlit_app.py          # Entry point — sidebar nav, page routing
└── components/
    ├── onboarding.py         # UserProfile form + risk gauge
    ├── portfolio_view.py     # Pie chart + weight table + pipeline trigger
    ├── performance_view.py   # Cumulative returns + annual bar chart
    ├── risk_view.py          # Metric cards + drawdown + stress table
    ├── explainability_view.py # Regime badge + SHAP bars + attribution
    └── backtest_view.py      # NAV chart + metrics vs benchmark + trade log
```

All `run_full_pipeline` calls are wrapped in `@st.cache_data` — results are recomputed only when inputs change.

---

## Testing

```bash
# Run full test suite
pytest tests/ -v

# With coverage report
pytest tests/ --cov=. --cov-report=term-missing

# Run a specific module
pytest tests/test_risk.py -v
pytest tests/test_pipeline.py -v
```

**Test files and coverage:**

| File | Tests | Key invariants |
|------|-------|----------------|
| `test_profiler.py` | 16 | Score bounds [0,1], monotonicity, λ range [0.5,10], DB persistence |
| `test_optimizer.py` | 17 | Weights sum=1, non-negative, max_weight cap, auto-floor infeasibility prevention |
| `test_forecasting.py` | 10 | No-lookahead (zero index overlap), prediction shape, CV structure |
| `test_backtest.py` | 38 | NAV[0]=capital, P&L math, tx cost deduction, benchmark attributes, rebalancer dates |
| `test_risk.py` | 34 | CVaR≤VaR invariant, formula verification vs scipy/numpy, full report keys |
| `test_regime.py` | 26 | 3 distinct labels, no dominant state, joblib round-trip determinism |
| `test_pipeline.py` | 26 | All PipelineResult fields, determinism, lambda adjustment, end-to-end |

---

## Environment Variables

| Variable | Example | Description |
|----------|---------|-------------|
| `DATABASE_URL` | `postgresql://user@localhost:5432/aqwms` | PostgreSQL connection string |

---

## Database Schema

| Table | Purpose |
|-------|---------|
| `prices` | OHLCV + adj_close per ticker per date |
| `features` | Engineered features per ticker per date |
| `user_profiles` | Saved investor profiles with risk scores |
| `portfolios` | Portfolio snapshots linked to user profiles |
| `backtest_results` | Backtest run metadata and metrics JSON |
| `model_registry` | Model training runs with CV metrics and artifact paths |

---

## CLI Reference

```bash
# Data
python data/fetch.py --tickers SPY AAPL MSFT --start 2018-01-01 --end 2024-12-31
python data/features.py --tickers SPY AAPL MSFT

# Training
python forecasting/trainer.py --tickers SPY AAPL --model xgboost
python forecasting/trainer.py --tickers SPY AAPL --model all --n-splits 5

# Regime detection
python regime/hmm_detector.py --ticker SPY --start 2015-01-01 --save-plot regime.png

# Pipeline
python pipeline/orchestrator.py --run-demo
python pipeline/orchestrator.py --tickers SPY AAPL MSFT --start 2018-01-01 --end 2023-12-31

# Dashboard
streamlit run app/streamlit_app.py

# Tests
pytest tests/ -v --tb=short
pytest tests/ --cov=. --cov-report=term-missing
```
