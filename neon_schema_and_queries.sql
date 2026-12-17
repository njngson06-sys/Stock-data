-- =====================================================================
-- QuantPulse VN V4.0 — Schema 9 bảng Neon PostgreSQL & Truy vấn kiểm tra
-- =====================================================================

CREATE TABLE IF NOT EXISTS stock_universe (
    ticker       TEXT PRIMARY KEY,
    exchange     TEXT,
    company_name TEXT,
    sector       TEXT,
    is_active    BOOLEAN DEFAULT TRUE,
    updated_at   TEXT
);

CREATE TABLE IF NOT EXISTS daily_prices (
    trading_date  DATE NOT NULL,
    open          DOUBLE PRECISION,
    high          DOUBLE PRECISION,
    low           DOUBLE PRECISION,
    close         DOUBLE PRECISION,
    volume        BIGINT,
    ticker        TEXT NOT NULL,
    source        TEXT,
    snapshot_date DATE,
    PRIMARY KEY (ticker, trading_date)
);

CREATE TABLE IF NOT EXISTS market_benchmarks (
    symbol        TEXT NOT NULL,
    trading_date  DATE NOT NULL,
    open          DOUBLE PRECISION,
    high          DOUBLE PRECISION,
    low           DOUBLE PRECISION,
    close         DOUBLE PRECISION,
    volume        BIGINT,
    source        TEXT,
    snapshot_date DATE,
    PRIMARY KEY (symbol, trading_date)
);

CREATE TABLE IF NOT EXISTS stock_fundamentals (
    ticker            TEXT PRIMARY KEY,
    pe                DOUBLE PRECISION,
    pb                DOUBLE PRECISION,
    eps               DOUBLE PRECISION,
    roe               DOUBLE PRECISION,
    roa               DOUBLE PRECISION,
    market_cap        DOUBLE PRECISION,
    rev_growth_yoy    DOUBLE PRECISION,
    profit_growth_yoy DOUBLE PRECISION,
    debt_to_equity    DOUBLE PRECISION,
    dividend_yield    DOUBLE PRECISION,
    report_date       TEXT,
    source            TEXT,
    updated_at        TEXT
);

CREATE TABLE IF NOT EXISTS foreign_proprietary_flow (
    ticker              TEXT NOT NULL,
    trading_date        DATE NOT NULL,
    foreign_buy_val     DOUBLE PRECISION,
    foreign_sell_val    DOUBLE PRECISION,
    foreign_net_val     DOUBLE PRECISION,
    foreign_net_vol     BIGINT,
    foreign_room_pct    DOUBLE PRECISION,
    prop_net_val        DOUBLE PRECISION,
    prop_net_vol        BIGINT,
    foreign_net_val_5d  DOUBLE PRECISION,
    foreign_net_val_20d DOUBLE PRECISION,
    prop_net_val_5d     DOUBLE PRECISION,
    source              TEXT,
    PRIMARY KEY (ticker, trading_date)
);

CREATE TABLE IF NOT EXISTS market_news (
    ticker       TEXT NOT NULL,
    title        TEXT NOT NULL,
    summary      TEXT,
    url          TEXT,
    source       TEXT,
    published_at TEXT,
    sentiment    TEXT,
    fetched_at   TEXT,
    PRIMARY KEY (ticker, title)
);

CREATE TABLE IF NOT EXISTS indicators (
    ticker             TEXT NOT NULL,
    trading_date       DATE NOT NULL,
    exchange           TEXT,
    sector             TEXT,
    close              DOUBLE PRECISION,
    volume             BIGINT,
    avg_val_20d        DOUBLE PRECISION,
    ma20               DOUBLE PRECISION,
    ma50               DOUBLE PRECISION,
    ma100              DOUBLE PRECISION,
    ma200              DOUBLE PRECISION,
    pct_1d             DOUBLE PRECISION,
    pct_5d             DOUBLE PRECISION,
    pct_20d            DOUBLE PRECISION,
    pct_60d            DOUBLE PRECISION,
    vol_ratio          DOUBLE PRECISION,
    high_52w           DOUBLE PRECISION,
    low_52w            DOUBLE PRECISION,
    pct_from_high_52w  DOUBLE PRECISION,
    support_20d        DOUBLE PRECISION,
    resistance_20d     DOUBLE PRECISION,
    stop_loss_atr      DOUBLE PRECISION,
    target_atr         DOUBLE PRECISION,
    rr_ratio           DOUBLE PRECISION,
    rsi_14             DOUBLE PRECISION,
    rsi_label          TEXT,
    mfi_14             DOUBLE PRECISION,
    mfi_label          TEXT,
    cmf_20             DOUBLE PRECISION,
    cmf_label          TEXT,
    adx_14             DOUBLE PRECISION,
    plus_di_14         DOUBLE PRECISION,
    minus_di_14        DOUBLE PRECISION,
    adx_label          TEXT,
    macd               DOUBLE PRECISION,
    macd_signal        DOUBLE PRECISION,
    macd_hist          DOUBLE PRECISION,
    bb_upper           DOUBLE PRECISION,
    bb_mid             DOUBLE PRECISION,
    bb_lower           DOUBLE PRECISION,
    bb_pct_b           DOUBLE PRECISION,
    bb_width           DOUBLE PRECISION,
    atr_14             DOUBLE PRECISION,
    atr_pct            DOUBLE PRECISION,
    rs_20d             DOUBLE PRECISION,
    rs_60d             DOUBLE PRECISION,
    pe                 DOUBLE PRECISION,
    pb                 DOUBLE PRECISION,
    eps                DOUBLE PRECISION,
    roe                DOUBLE PRECISION,
    roa                DOUBLE PRECISION,
    market_cap         DOUBLE PRECISION,
    rev_growth_yoy     DOUBLE PRECISION,
    profit_growth_yoy  DOUBLE PRECISION,
    debt_to_equity     DOUBLE PRECISION,
    dividend_yield     DOUBLE PRECISION,
    foreign_net_bn     DOUBLE PRECISION,
    foreign_net_5d_bn  DOUBLE PRECISION,
    foreign_net_20d_bn DOUBLE PRECISION,
    foreign_room_pct   DOUBLE PRECISION,
    prop_net_bn        DOUBLE PRECISION,
    prop_net_5d_bn     DOUBLE PRECISION,
    score_trend        INTEGER,
    score_momentum     INTEGER,
    score_flow         INTEGER,
    score_rs           INTEGER,
    quant_score        INTEGER,
    fundamental_score  DOUBLE PRECISION,
    inst_flow_score    DOUBLE PRECISION,
    composite_score    INTEGER,
    signal_badge       TEXT,
    composite_badge    TEXT,
    patterns           TEXT,
    insight_text       TEXT,
    PRIMARY KEY (ticker, trading_date)
);

CREATE TABLE IF NOT EXISTS market_daily_summary (
    trading_date         DATE PRIMARY KEY,
    total_tickers        INTEGER,
    hose_count           INTEGER,
    hnx_count            INTEGER,
    upcom_count          INTEGER,
    above_ma20           INTEGER,
    above_ma50           INTEGER,
    above_ma200          INTEGER,
    breadth_ma20_pct     DOUBLE PRECISION,
    bull_count           INTEGER,
    neutral_count        INTEGER,
    bear_count           INTEGER,
    oversold_count       INTEGER,
    breakout_count       INTEGER,
    avg_score            DOUBLE PRECISION,
    foreign_net_total_bn DOUBLE PRECISION,
    prop_net_total_bn    DOUBLE PRECISION,
    vni_close            DOUBLE PRECISION,
    vni_pct_1d           DOUBLE PRECISION,
    regime_label         TEXT
);

CREATE TABLE IF NOT EXISTS score_backtest (
    bucket       TEXT PRIMARY KEY,
    sample_5d    INTEGER,
    avg_ret_5d   DOUBLE PRECISION,
    win_rate_5d  DOUBLE PRECISION,
    sample_10d   INTEGER,
    avg_ret_10d  DOUBLE PRECISION,
    win_rate_10d DOUBLE PRECISION,
    sample_20d   INTEGER,
    avg_ret_20d  DOUBLE PRECISION,
    win_rate_20d DOUBLE PRECISION
);

-- Kiểm tra tổng số mã theo sàn
SELECT exchange, COUNT(*) AS so_ma, MAX(updated_at) AS cap_nhat_cuoi
FROM stock_universe
GROUP BY exchange
ORDER BY so_ma DESC;

-- Kiểm tra dung lượng bảng (theo dõi ngưỡng Neon Free Tier 0.5 GB)
SELECT relname AS bang, pg_size_pretty(pg_total_relation_size(relid)) AS dung_luong
FROM pg_catalog.pg_statio_user_tables
ORDER BY pg_total_relation_size(relid) DESC;

-- Top 20 cổ phiếu Composite cao + GTGD TB 20P >= 10 tỷ
WITH latest AS (
    SELECT ticker, MAX(trading_date) AS max_d FROM indicators GROUP BY ticker
)
SELECT i.ticker, i.exchange, i.sector, i.close, i.pct_1d,
       ROUND(i.avg_val_20d::numeric, 1) AS gtgd_20p_ty,
       i.pe, i.roe, i.foreign_net_5d_bn, i.prop_net_5d_bn,
       i.quant_score, i.fundamental_score, i.inst_flow_score,
       i.composite_score, i.composite_badge, i.patterns
FROM indicators i
JOIN latest l ON i.ticker = l.ticker AND i.trading_date = l.max_d
WHERE COALESCE(i.avg_val_20d, 0) >= 10
ORDER BY i.composite_score DESC, i.foreign_net_5d_bn DESC NULLS LAST
LIMIT 20;

-- Breakout KL lớn & Ngoại gom ròng 5 phiên
WITH latest AS (
    SELECT ticker, MAX(trading_date) AS max_d FROM indicators GROUP BY ticker
)
SELECT i.ticker, i.exchange, i.close, i.vol_ratio, i.rsi_14,
       i.foreign_net_5d_bn, i.composite_score, i.patterns
FROM indicators i
JOIN latest l ON i.ticker = l.ticker AND i.trading_date = l.max_d
WHERE i.patterns LIKE '%Breakout KL%'
  AND COALESCE(i.foreign_net_5d_bn, 0) > 0
ORDER BY i.composite_score DESC;

SELECT * FROM market_daily_summary ORDER BY trading_date DESC LIMIT 10;
SELECT * FROM score_backtest;
