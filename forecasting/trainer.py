"""
forecasting/trainer.py — Full training pipeline: load → CV → train final → persist.

CLI usage:
    python forecasting/trainer.py --tickers SPY AAPL --model all
    python forecasting/trainer.py --tickers SPY --model xgboost
    python forecasting/trainer.py --tickers SPY AAPL --model linear random_forest xgboost
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).parent.parent))

from db.db import get_engine, get_session
from data.loader import load_features
from forecasting.base_model import BaseForecaster
from forecasting.linear import LinearForecaster
from forecasting.tree_models import RandomForestForecaster, XGBoostForecaster
from forecasting.validation import walk_forward_cv

MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

FEATURE_COLS = ["return_1d", "vol_20d", "sma_20", "ema_50", "rsi_14", "momentum_12_1"]

MODEL_REGISTRY = {
    "linear":        lambda: LinearForecaster(alpha=1.0),
    "random_forest": lambda: RandomForestForecaster(n_estimators=200, max_depth=5),
    "xgboost":       lambda: XGBoostForecaster(n_estimators=300, max_depth=4),
}


# ── Data prep ─────────────────────────────────────────────────────────────────

def prepare_xy(features_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build (X, y) from a single-ticker features DataFrame.

    y = next-period log return (shift target back by 1, drop last row).
    This is strict no-lookahead: at row t, we predict return at t+1
    using only information available at t.
    """
    df = features_df.sort_values("date").copy()
    df["target"] = df["return_1d"].shift(-1)
    df = df.dropna(subset=FEATURE_COLS + ["target"])
    X = df[FEATURE_COLS].reset_index(drop=True)
    y = df["target"].reset_index(drop=True)
    return X, y


# ── Model persistence ─────────────────────────────────────────────────────────

def save_artifact(model: BaseForecaster, ticker: str, model_type: str) -> Path:
    path = MODELS_DIR / f"{ticker}_{model_type}.joblib"
    joblib.dump(model, path)
    return path


def load_artifact(ticker: str, model_type: str) -> BaseForecaster:
    path = MODELS_DIR / f"{ticker}_{model_type}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"No saved model at {path}. Run trainer.py first.")
    return joblib.load(path)


def load_or_train(ticker: str, model_type: str, **train_kwargs) -> BaseForecaster:
    """
    Load a saved model artifact if it exists, otherwise train and save it.

    Args:
        ticker:     Ticker symbol (e.g. 'SPY').
        model_type: One of 'linear', 'random_forest', 'xgboost'.
        **train_kwargs: Forwarded to train_ticker (n_splits, min_train_size).

    Returns:
        Fitted BaseForecaster instance.
    """
    path = MODELS_DIR / f"{ticker}_{model_type}.joblib"
    if path.exists():
        return joblib.load(path)
    print(f"No artifact found for {ticker}/{model_type} — training now...")
    train_ticker(ticker, model_types=[model_type], **train_kwargs)
    return joblib.load(path)


def log_to_registry(model_type: str, ticker: str, metrics: dict, artifact_path: Path) -> None:
    with get_session() as session:
        session.execute(text("""
            INSERT INTO model_registry (model_type, target, trained_at, metrics_json, artifact_path)
            VALUES (:model_type, :target, :trained_at, :metrics_json, :artifact_path)
        """), {
            "model_type":    model_type,
            "target":        f"{ticker}_return_1d",
            "trained_at":    datetime.now(timezone.utc),
            "metrics_json":  json.dumps(metrics),
            "artifact_path": str(artifact_path),
        })


# ── Main training function ────────────────────────────────────────────────────

def train_ticker(
    ticker: str,
    model_types: list[str],
    n_splits: int = 5,
    min_train_size: int = 252,
) -> dict:
    """
    Full pipeline for one ticker:
        1. Load features from DB
        2. Prepare (X, y)
        3. Walk-forward CV for each model
        4. Train final model on full dataset
        5. Save artifact + log to model_registry

    Returns: dict of {model_type: cv_metrics}
    """
    print(f"\n{'='*55}")
    print(f"  Training ticker: {ticker}")
    print(f"{'='*55}")

    feat_df = load_features([ticker])
    if feat_df.empty:
        print(f"  No features found for {ticker}. Run data/features.py first.")
        return {}

    X, y = prepare_xy(feat_df)
    print(f"  Dataset: {len(X)} rows, {len(FEATURE_COLS)} features")

    results = {}
    for model_type in model_types:
        print(f"\n  [{model_type}]")
        model = MODEL_REGISTRY[model_type]()

        # Walk-forward CV
        try:
            cv = walk_forward_cv(model, X, y, n_splits=n_splits, min_train_size=min_train_size)
            print(f"    CV mean_mse={cv['mean_mse']:.6f}  mean_mae={cv['mean_mae']:.6f}")
            for f in cv["folds"]:
                print(f"      fold {f['fold']}: train={f['train_size']} test={f['test_size']} "
                      f"mse={f['mse']:.6f} mae={f['mae']:.6f}")
        except ValueError as e:
            print(f"    CV skipped: {e}")
            cv = {"mean_mse": None, "mean_mae": None, "folds": []}

        # Final model on all data
        final_model = MODEL_REGISTRY[model_type]()
        final_model.fit(X, y)

        # Persist
        artifact_path = save_artifact(final_model, ticker, model_type)
        log_to_registry(model_type, ticker, cv, artifact_path)
        print(f"    Saved → {artifact_path.name}")

        results[model_type] = cv

    return results


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args():
    parser = argparse.ArgumentParser(description="Train return forecasting models.")
    parser.add_argument("--tickers", nargs="+", required=True, help="Ticker symbols")
    parser.add_argument(
        "--model",
        nargs="+",
        default=["all"],
        choices=["all", "linear", "random_forest", "xgboost"],
        help="Model type(s) to train. 'all' trains all three.",
    )
    parser.add_argument("--n-splits",       type=int, default=5,   help="Walk-forward CV folds")
    parser.add_argument("--min-train-size", type=int, default=252, help="Min training rows (default 252)")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    model_types = list(MODEL_REGISTRY.keys()) if "all" in args.model else args.model

    for ticker in [t.upper() for t in args.tickers]:
        train_ticker(
            ticker=ticker,
            model_types=model_types,
            n_splits=args.n_splits,
            min_train_size=args.min_train_size,
        )

    print("\nAll done.")
