"""
pipeline/orchestrator.py — End-to-end pipeline orchestrator for AQWMS.

Ties together every module:
    data fetch → regime detection → model training → return forecasting
    → covariance estimation → MVO optimization → backtesting
    → risk reporting → SHAP explanations → PipelineResult

Usage:
    from pipeline.orchestrator import run_full_pipeline
    result = run_full_pipeline(user_profile, tickers, start, end)

CLI:
    python pipeline/orchestrator.py --run-demo
"""

import argparse
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.fetch import fetch_prices, upsert_prices
from data.features import compute_features
from data.loader import load_adj_close_matrix, load_features, load_prices
from db.db import get_engine, get_session
from backtesting.benchmark import run_benchmark
from backtesting.engine import BacktestEngine, BacktestResult
from backtesting.rebalancer import CalendarRebalancer
from explainability.shap_explainer import explain_forecast, explain_portfolio
from forecasting.trainer import FEATURE_COLS, load_or_train, prepare_xy
from optimizer.mean_variance import optimize
from profiler.risk import UserProfile
from regime.hmm_detector import detect_regime, fit_hmm, get_regime_history
from risk.metrics import full_risk_report
from sqlalchemy import text


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class PipelineResult:
    # Core outputs
    weights:      dict                  # ticker → portfolio weight
    backtest:     BacktestResult        # full backtest with NAV, trades, returns
    risk_report:  dict                  # full_risk_report output
    shap:         dict                  # {ticker: shap_values_df} per ticker
    regime:       str                   # current detected regime label

    # Metadata
    tickers:      list
    start_date:   str
    end_date:     str
    model_type:   str
    lambda_used:  float                 # effective lambda after regime adjustment
    lambda_base:  float                 # original lambda from user profile
    regime_multiplier: float            # how much lambda was scaled
    run_timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    # Optional enriched outputs
    benchmark:    object = None         # BenchmarkResult for SPY
    expected_returns: dict = field(default_factory=dict)


# ── Regime lambda adjustment ──────────────────────────────────────────────────

REGIME_MULTIPLIERS = {
    "bull":     1.0,
    "bear":     1.5,
    "high_vol": 2.0,
}


def _adjust_lambda(base_lambda: float, regime: str) -> tuple[float, float]:
    """Return (adjusted_lambda, multiplier) based on regime."""
    mult = REGIME_MULTIPLIERS.get(regime, 1.0)
    return base_lambda * mult, mult


# ── Data helpers ──────────────────────────────────────────────────────────────

def _data_in_db(tickers: list, start: str, end: str) -> bool:
    """Return True if all tickers have price data covering [start, end]."""
    engine = get_engine()
    with engine.connect() as conn:
        result = conn.execute(
            text("""
                SELECT COUNT(DISTINCT ticker)
                FROM prices
                WHERE ticker = ANY(:tickers)
                  AND date >= :start
                  AND date <= :end
            """),
            {"tickers": tickers, "start": start, "end": end},
        )
        count = result.scalar() or 0
    return count == len(tickers)


def _features_in_db(tickers: list) -> bool:
    """Return True if all tickers have at least some features computed."""
    engine = get_engine()
    with engine.connect() as conn:
        result = conn.execute(
            text("SELECT COUNT(DISTINCT ticker) FROM features WHERE ticker = ANY(:tickers)"),
            {"tickers": tickers},
        )
        count = result.scalar() or 0
    return count == len(tickers)


def _ensure_data(tickers: list, start: str, end: str) -> None:
    """Fetch and feature-engineer data, skipping tickers already in DB."""
    # Prices
    if not _data_in_db(tickers, start, end):
        print(f"[orchestrator] Fetching prices for {tickers} ...")
        prices_df = fetch_prices(tickers, start, end)
        upsert_prices(prices_df)
    else:
        print("[orchestrator] Prices already in DB — skipping fetch.")

    # Features
    if not _features_in_db(tickers):
        print("[orchestrator] Computing features ...")
        long_prices = load_prices(tickers, start=start, end=end)
        for ticker in tickers:
            ticker_prices = long_prices[long_prices["ticker"] == ticker].copy()
            if ticker_prices.empty:
                print(f"  [skip] No prices for {ticker}")
                continue
            feat_df = compute_features(ticker, ticker_prices)
            # Upsert features to DB
            engine = get_engine()
            feat_df.to_sql("features", engine, if_exists="append", index=False,
                           method="multi")
        print("[orchestrator] Features computed and stored.")
    else:
        print("[orchestrator] Features already in DB — skipping computation.")


# ── Expected returns from model predictions ───────────────────────────────────

def _predict_expected_returns(
    tickers: list,
    model_type: str,
    features_df: pd.DataFrame,
) -> dict:
    """
    For each ticker, load/train model and predict the next-period return.
    Returns dict[ticker → annualised expected return].
    """
    expected_returns = {}
    for ticker in tickers:
        ticker_feat = features_df[features_df["ticker"] == ticker].copy()
        if ticker_feat.empty or len(ticker_feat) < 30:
            print(f"  [skip] Insufficient features for {ticker}")
            continue

        model = load_or_train(ticker, model_type)
        X, _ = prepare_xy(ticker_feat)
        if X.empty:
            continue

        # Use the last row's features for the next-period prediction
        X_latest = X.iloc[[-1]]
        daily_pred = float(model.predict(X_latest)[0])
        expected_returns[ticker] = daily_pred * 252  # annualise

    return expected_returns


# ── Covariance matrix ─────────────────────────────────────────────────────────

def _compute_covariance(
    tickers: list,
    start: str,
    end: str,
    min_periods: int = 60,
) -> pd.DataFrame:
    """Compute sample annualised covariance matrix from adj_close prices."""
    wide = load_adj_close_matrix(tickers, start=start, end=end)
    if wide.empty:
        return pd.DataFrame()
    returns = wide.pct_change().dropna(how="all")
    cov = returns.cov() * 252  # annualise
    return cov


# ── SHAP explanations ─────────────────────────────────────────────────────────

def _compute_shap(
    tickers: list,
    model_type: str,
    features_df: pd.DataFrame,
    n_background: int = 50,
) -> dict:
    """Return {ticker: shap_df} for each ticker."""
    shap_results = {}
    for ticker in tickers:
        ticker_feat = features_df[features_df["ticker"] == ticker].copy()
        if ticker_feat.empty or len(ticker_feat) < 10:
            continue
        try:
            model = load_or_train(ticker, model_type)
            X, _ = prepare_xy(ticker_feat)
            if len(X) < 2:
                continue
            background = X.iloc[:min(n_background, len(X) - 1)]
            X_explain  = X.iloc[[-1]]
            shap_df = explain_forecast(model, X_explain, background)
            shap_results[ticker] = shap_df
        except Exception as exc:
            print(f"  [SHAP] {ticker} failed: {exc}")
    return shap_results


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_full_pipeline(
    user_profile: UserProfile,
    tickers: list,
    start_date: str,
    end_date: str,
    model_type: str = "xgboost",
) -> PipelineResult:
    """
    Run the complete AQWMS pipeline end-to-end.

    Steps:
        1. Fetch & feature-engineer data (skip if cached in DB)
        2. Detect market regime (fit HMM on SPY/first-ticker returns)
        3. Train/load forecasting model
        4. Generate expected_returns from model predictions
        5. Compute sample covariance from price history
        6. Adjust lambda by regime (bull: ×1, bear: ×1.5, high_vol: ×2)
        7. Optimize portfolio via MVO
        8. Run backtest with CalendarRebalancer (monthly)
        9. Compute full_risk_report
        10. Generate SHAP explanations
        11. Return PipelineResult dataclass

    Args:
        user_profile: UserProfile with risk_score and lambda_.
        tickers:      List of ticker symbols.
        start_date:   ISO date string (YYYY-MM-DD).
        end_date:     ISO date string (YYYY-MM-DD).
        model_type:   One of 'linear', 'random_forest', 'xgboost'.

    Returns:
        PipelineResult with all module outputs.
    """
    print(f"\n{'='*60}")
    print(f"  AQWMS Pipeline  |  {len(tickers)} tickers  |  {model_type}")
    print(f"  {start_date} → {end_date}")
    print(f"{'='*60}")

    # ── Step 1: Data ──────────────────────────────────────────────────────────
    print("\n[1/10] Ensuring data ...")
    _ensure_data(tickers, start_date, end_date)

    # ── Step 2: Regime detection ──────────────────────────────────────────────
    print("\n[2/10] Detecting market regime ...")
    regime_ticker = "SPY" if "SPY" in tickers else tickers[0]
    prices_long   = load_prices([regime_ticker], start=start_date, end=end_date)
    wide_regime   = prices_long.pivot(index="date", columns="ticker", values="adj_close")
    wide_regime.index = pd.to_datetime(wide_regime.index)
    regime_returns = wide_regime[regime_ticker].pct_change().dropna()

    regime = "bull"  # safe default
    try:
        hmm_model = fit_hmm(regime_returns, n_components=3)
        # Use last 60 days to detect current regime
        recent = regime_returns.iloc[-60:].to_numpy()
        regime = detect_regime(hmm_model, recent)
        print(f"  Regime: {regime}")
    except Exception as exc:
        print(f"  Regime detection failed ({exc}) — defaulting to 'bull'")

    # ── Step 3 & 4: Model + expected returns ──────────────────────────────────
    print(f"\n[3-4/10] Loading/training {model_type} models ...")
    features_df = load_features(tickers, start=start_date, end=end_date)
    expected_returns = _predict_expected_returns(tickers, model_type, features_df)

    if not expected_returns:
        raise RuntimeError("No expected returns could be computed. Check that features exist in DB.")
    print(f"  Expected returns: { {t: round(v,4) for t, v in expected_returns.items()} }")

    # ── Step 5: Covariance ────────────────────────────────────────────────────
    print("\n[5/10] Computing covariance matrix ...")
    cov_matrix = _compute_covariance(tickers, start_date, end_date)
    available  = [t for t in expected_returns if t in cov_matrix.columns]
    if not available:
        raise RuntimeError("Covariance matrix has no overlap with expected returns tickers.")
    expected_returns = {t: expected_returns[t] for t in available}
    cov_matrix = cov_matrix.loc[available, available]

    # ── Step 6: Lambda adjustment ─────────────────────────────────────────────
    from profiler.risk import compute_risk_score, map_to_lambda as _map_lambda
    risk_score  = compute_risk_score(user_profile)
    base_lambda = _map_lambda(risk_score)
    adj_lambda, mult = _adjust_lambda(base_lambda, regime)
    print(f"\n[6/10] Lambda adjustment: {base_lambda:.2f} × {mult:.1f} = {adj_lambda:.2f}  (regime={regime})")

    # ── Step 7: Optimize ──────────────────────────────────────────────────────
    print("\n[7/10] Optimizing portfolio ...")
    weights = optimize(expected_returns, cov_matrix, lambda_=adj_lambda)
    if weights is None:
        # Fallback: equal weight
        print("  MVO infeasible — falling back to equal weights.")
        weights = {t: 1.0 / len(available) for t in available}
    print(f"  Weights: { {t: round(w, 4) for t, w in weights.items()} }")

    # ── Step 8: Backtest ──────────────────────────────────────────────────────
    print("\n[8/10] Running backtest ...")
    prices_wide = load_adj_close_matrix(tickers, start=start_date, end=end_date)
    rebalancer  = CalendarRebalancer(frequency="monthly")
    rb_dates    = rebalancer.get_dates(prices_wide)

    weights_schedule = {d: weights for d in rb_dates}
    engine  = BacktestEngine(prices_wide)
    backtest = engine.run(weights_schedule)
    print(f"  NAV: {backtest.portfolio_values.iloc[0]:,.0f} → "
          f"{backtest.portfolio_values.iloc[-1]:,.0f}  "
          f"({len(backtest.portfolio_values)} days)")

    # Benchmark
    benchmark = None
    if "SPY" in tickers or True:
        bmark_ticker = "SPY" if "SPY" in tickers else tickers[0]
        try:
            benchmark = run_benchmark(prices_wide, ticker=bmark_ticker)
        except Exception as exc:
            print(f"  Benchmark failed: {exc}")

    # ── Step 9: Risk report ───────────────────────────────────────────────────
    print("\n[9/10] Computing risk report ...")
    risk_report = full_risk_report(backtest.daily_returns, backtest.portfolio_values)
    print(f"  Sharpe={risk_report['sharpe']:.3f}  "
          f"CAGR={risk_report['cagr']:.2%}  "
          f"MaxDD={risk_report['max_drawdown']:.2%}")

    # ── Step 10: SHAP ─────────────────────────────────────────────────────────
    print("\n[10/10] Computing SHAP explanations ...")
    shap_results = _compute_shap(available, model_type, features_df)
    print(f"  SHAP computed for: {list(shap_results.keys())}")

    print(f"\n{'='*60}")
    print("  Pipeline complete.")
    print(f"{'='*60}\n")

    return PipelineResult(
        weights=weights,
        backtest=backtest,
        risk_report=risk_report,
        shap=shap_results,
        regime=regime,
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
        model_type=model_type,
        lambda_used=adj_lambda,
        lambda_base=base_lambda,
        regime_multiplier=mult,
        benchmark=benchmark,
        expected_returns=expected_returns,
    )


# ── CLI demo ──────────────────────────────────────────────────────────────────

def _parse_args():
    parser = argparse.ArgumentParser(description="Run the AQWMS pipeline end-to-end.")
    parser.add_argument("--run-demo", action="store_true", help="Run demo with SPY + AAPL")
    parser.add_argument("--tickers", nargs="+", default=["SPY", "AAPL"])
    parser.add_argument("--start",   default="2020-01-01")
    parser.add_argument("--end",     default="2024-12-31")
    parser.add_argument("--model",   default="xgboost",
                        choices=["linear", "random_forest", "xgboost"])
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    if not args.run_demo and not args.tickers:
        print("Pass --run-demo or --tickers TICK1 TICK2 ...")
        sys.exit(1)

    from profiler.risk import UserProfile

    profile = UserProfile(
        age=30,
        income=100_000,
        horizon=10,
        goal="growth",
        risk_tolerance=6,
    )

    tickers = [t.upper() for t in args.tickers]
    result  = run_full_pipeline(
        user_profile=profile,
        tickers=tickers,
        start_date=args.start,
        end_date=args.end,
        model_type=args.model,
    )

    print("\n── Pipeline Result Summary ──")
    print(f"  Regime:           {result.regime}")
    print(f"  Lambda base/used: {result.lambda_base:.2f} / {result.lambda_used:.2f}")
    print(f"  Weights:")
    for t, w in result.weights.items():
        print(f"    {t:>6}: {w:.4f}")
    print(f"  Backtest NAV:     ${result.backtest.portfolio_values.iloc[-1]:,.2f}")
    print(f"  Sharpe:           {result.risk_report['sharpe']:.3f}")
    print(f"  CAGR:             {result.risk_report['cagr']:.2%}")
    print(f"  Max Drawdown:     {result.risk_report['max_drawdown']:.2%}")
    print(f"  SHAP tickers:     {list(result.shap.keys())}")
    if result.benchmark:
        print(f"  Benchmark NAV:    ${result.benchmark.portfolio_values.iloc[-1]:,.2f}")
