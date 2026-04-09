-- AQWMS Database Schema
-- Run via: init_db() in db/db.py

CREATE TABLE IF NOT EXISTS prices (
    id          BIGSERIAL PRIMARY KEY,
    ticker      VARCHAR(20)    NOT NULL,
    date        DATE           NOT NULL,
    open        NUMERIC(18,6),
    high        NUMERIC(18,6),
    low         NUMERIC(18,6),
    close       NUMERIC(18,6),
    volume      BIGINT,
    adj_close   NUMERIC(18,6),
    UNIQUE (ticker, date)
);

CREATE INDEX IF NOT EXISTS idx_prices_ticker_date ON prices (ticker, date);

CREATE TABLE IF NOT EXISTS features (
    id            BIGSERIAL PRIMARY KEY,
    ticker        VARCHAR(20)    NOT NULL,
    date          DATE           NOT NULL,
    return_1d     NUMERIC(18,8),
    vol_20d       NUMERIC(18,8),
    sma_20        NUMERIC(18,6),
    ema_50        NUMERIC(18,6),
    rsi_14        NUMERIC(10,4),
    momentum_12_1 NUMERIC(18,8),
    UNIQUE (ticker, date)
);

CREATE INDEX IF NOT EXISTS idx_features_ticker_date ON features (ticker, date);

CREATE TABLE IF NOT EXISTS user_profiles (
    id             UUID           PRIMARY KEY DEFAULT gen_random_uuid(),
    age            INTEGER        NOT NULL,
    income         NUMERIC(18,2)  NOT NULL,
    horizon        INTEGER        NOT NULL,
    goal           VARCHAR(50)    NOT NULL,
    risk_tolerance INTEGER        NOT NULL CHECK (risk_tolerance BETWEEN 1 AND 10),
    risk_score     NUMERIC(6,4)   NOT NULL,
    lambda         NUMERIC(10,4)  NOT NULL,
    created_at     TIMESTAMPTZ    NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS portfolios (
    id             UUID           PRIMARY KEY DEFAULT gen_random_uuid(),
    profile_id     UUID           NOT NULL REFERENCES user_profiles(id) ON DELETE CASCADE,
    weights_json   JSONB          NOT NULL,
    optimizer_mode VARCHAR(30)    NOT NULL DEFAULT 'mean_variance',
    regime         VARCHAR(20),
    created_at     TIMESTAMPTZ    NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_portfolios_profile_id ON portfolios (profile_id);

CREATE TABLE IF NOT EXISTS backtest_results (
    id               BIGSERIAL      PRIMARY KEY,
    portfolio_id     UUID           NOT NULL REFERENCES portfolios(id) ON DELETE CASCADE,
    date             DATE           NOT NULL,
    portfolio_value  NUMERIC(18,4)  NOT NULL,
    benchmark_value  NUMERIC(18,4)  NOT NULL,
    drawdown         NUMERIC(10,6),
    UNIQUE (portfolio_id, date)
);

CREATE INDEX IF NOT EXISTS idx_backtest_portfolio_date ON backtest_results (portfolio_id, date);

CREATE TABLE IF NOT EXISTS model_registry (
    id            BIGSERIAL      PRIMARY KEY,
    model_type    VARCHAR(50)    NOT NULL,
    target        VARCHAR(50)    NOT NULL,
    trained_at    TIMESTAMPTZ    NOT NULL DEFAULT NOW(),
    metrics_json  JSONB,
    artifact_path TEXT
);
