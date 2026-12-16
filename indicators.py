import os
import sys
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

# --- NGƯỠNG CHỈ BÁO (DÙNG CHUNG VỚI charts.py) ---
RSI_PERIOD = 14
RSI_OVERBOUGHT = 70.0
RSI_OVERSOLD = 30.0

MFI_PERIOD = 14
MFI_OVERBOUGHT = 80.0
MFI_OVERSOLD = 20.0

CMF_PERIOD = 20
CMF_INFLOW = 0.05
CMF_OUTFLOW = -0.05

ADX_PERIOD = 14
ADX_STRONG = 25.0
ADX_WEAK = 20.0

# Lấy 90 phiên thuộc snapshot_date mới nhất của từng mã
PRICE_QUERY = """
SELECT p.ticker, p.trading_date, p.open, p.high, p.low, p.close, p.volume
FROM daily_prices p
JOIN (
    SELECT ticker, MAX(snapshot_date) AS max_snap
    FROM daily_prices
    GROUP BY ticker
) latest
  ON p.ticker = latest.ticker AND p.snapshot_date = latest.max_snap
ORDER BY p.ticker, p.trading_date
"""


def make_engine():
    raw_url = os.environ.get("DATABASE_URL", "").strip().strip("'\"")
    if not raw_url:
        print("LỖI: Chưa cấu hình biến môi trường DATABASE_URL.")
        sys.exit(1)
    if raw_url.startswith("postgres://"):
        raw_url = "postgresql://" + raw_url[len("postgres://") :]
    return create_engine(
        raw_url, connect_args={"connect_timeout": 30}, pool_pre_ping=True
    )


def wilder_average(series: pd.Series, period: int) -> pd.Series:
    """Trung bình làm mượt kiểu Wilder."""
    arr = series.to_numpy(dtype=float)
    out = np.full(len(arr), np.nan, dtype=float)
    valid_idx = np.flatnonzero(~np.isnan(arr))
    if len(valid_idx) < period:
        return pd.Series(out, index=series.index)

    seed_pos = valid_idx[period - 1]
    out[seed_pos] = np.mean(arr[valid_idx[:period]])
    out[seed_pos + 1 :] = arr[seed_pos + 1 :]

    seeded = pd.Series(out, index=series.index)
    return seeded.ewm(alpha=1.0 / period, adjust=False).mean()


def calc_rsi(close: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = wilder_average(gain, period)
    avg_loss = wilder_average(loss, period)

    total = avg_gain + avg_loss
    rsi = 100.0 * avg_gain / total
    rsi = rsi.where(total != 0, 50.0)
    return rsi.where(avg_gain.notna() & avg_loss.notna(), np.nan)


def calc_mfi(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: int = MFI_PERIOD,
) -> pd.Series:
    tp = (high + low + close) / 3.0
    mf = tp * volume
    tp_diff = tp.diff()

    pos_mf = mf.where(tp_diff > 0, 0.0)
    neg_mf = mf.where(tp_diff < 0, 0.0)

    pos_sum = pos_mf.rolling(period).sum()
    neg_sum = neg_mf.rolling(period).sum()
    total = pos_sum + neg_sum

    out = 100.0 * pos_sum / total
    out = out.where(total != 0, 50.0)
    out.iloc[:period] = np.nan
    return out


def calc_cmf(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: int = CMF_PERIOD,
) -> pd.Series:
    hl = (high - low).replace(0, np.nan)
    mfm = (((close - low) - (high - close)) / hl).fillna(0.0)
    mfv = mfm * volume

    vol_sum = volume.rolling(period).sum().replace(0, np.nan)
    return mfv.rolling(period).sum() / vol_sum


def calc_adx(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = ADX_PERIOD
) -> tuple:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1, skipna=False)

    up_move = high - high.shift(1)
    down_move = low.shift(1) - low

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=high.index,
    ).where(up_move.notna() & down_move.notna(), np.nan)

    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=high.index,
    ).where(up_move.notna() & down_move.notna(), np.nan)

    atr = wilder_average(tr, period)
    smooth_plus = wilder_average(plus_dm, period)
    smooth_minus = wilder_average(minus_dm, period)

    atr_safe = atr.replace(0, np.nan)
    plus_di = 100.0 * smooth_plus / atr_safe
    minus_di = 100.0 * smooth_minus / atr_safe

    di_sum = plus_di + minus_di
    dx = (100.0 * (plus_di - minus_di).abs() / di_sum).where(di_sum != 0, 0.0)
    dx = dx.where(plus_di.notna() & minus_di.notna(), np.nan)

    adx = wilder_average(dx, period)
    return adx, plus_di, minus_di


def label_rsi(val: float) -> str:
    if pd.isna(val):
        return ""
    if val >= RSI_OVERBOUGHT:
        return "quá mua"
    if val <= RSI_OVERSOLD:
        return "quá bán"
    return "trung tính"


def label_mfi(val: float) -> str:
    if pd.isna(val):
        return ""
    if val >= MFI_OVERBOUGHT:
        return "quá mua"
    if val <= MFI_OVERSOLD:
        return "quá bán"
    return "trung tính"


def label_cmf(val: float) -> str:
    if pd.isna(val):
        return ""
    if val > CMF_INFLOW:
        return "dòng tiền vào"
    if val < CMF_OUTFLOW:
        return "dòng tiền ra"
    return "trung tính"


def label_adx(row) -> str:
    adx_val = row["adx_14"]
    if pd.isna(adx_val):
        return ""
    if adx_val >= ADX_STRONG:
        return "xu hướng tăng" if row["plus_di_14"] > row["minus_di_14"] else "xu hướng giảm"
    if adx_val >= ADX_WEAK:
        return "xu hướng yếu"
    return "đi ngang"


def compute(prices_df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for ticker, group in prices_df.groupby("ticker", sort=True):
        df = (
            group.dropna(subset=["open", "high", "low", "close", "volume"])
            .drop_duplicates("trading_date", keep="last")
            .sort_values("trading_date")
            .reset_index(drop=True)
        )
        if df.empty:
            continue

        df["rsi_14"] = calc_rsi(df["close"], RSI_PERIOD)
        df["mfi_14"] = calc_mfi(
            df["high"], df["low"], df["close"], df["volume"], MFI_PERIOD
        )
        df["cmf_20"] = calc_cmf(
            df["high"], df["low"], df["close"], df["volume"], CMF_PERIOD
        )
        df["adx_14"], df["plus_di_14"], df["minus_di_14"] = calc_adx(
            df["high"], df["low"], df["close"], ADX_PERIOD
        )

        df["rsi_label"] = df["rsi_14"].map(label_rsi)
        df["mfi_label"] = df["mfi_14"].map(label_mfi)
        df["cmf_label"] = df["cmf_20"].map(label_cmf)
        df["adx_label"] = df.apply(label_adx, axis=1)

        for col in ["close", "rsi_14", "mfi_14", "adx_14", "plus_di_14", "minus_di_14"]:
            df[col] = df[col].round(2)
        df["cmf_20"] = df["cmf_20"].round(3)

        results.append(
            df[
                [
                    "ticker",
                    "trading_date",
                    "close",
                    "rsi_14",
                    "rsi_label",
                    "mfi_14",
                    "mfi_label",
                    "cmf_20",
                    "cmf_label",
                    "adx_14",
                    "plus_di_14",
                    "minus_di_14",
                    "adx_label",
                ]
            ]
        )

    if not results:
        return pd.DataFrame()
    return pd.concat(results, ignore_index=True)


def run():
    engine = make_engine()
    with engine.connect() as conn:
        prices_df = pd.read_sql(text(PRICE_QUERY), conn)

    if prices_df.empty:
        print("LỖI: Bảng daily_prices không có dữ liệu.")
        sys.exit(1)

    ind_df = compute(prices_df)
    if ind_df.empty:
        print("LỖI: Không tính được chỉ báo nào.")
        sys.exit(1)

    create_sql = """
    CREATE TABLE IF NOT EXISTS indicators (
        ticker       TEXT NOT NULL,
        trading_date DATE NOT NULL,
        close        DOUBLE PRECISION,
        rsi_14       DOUBLE PRECISION,
        rsi_label    TEXT,
        mfi_14       DOUBLE PRECISION,
        mfi_label    TEXT,
        cmf_20       DOUBLE PRECISION,
        cmf_label    TEXT,
        adx_14       DOUBLE PRECISION,
        plus_di_14   DOUBLE PRECISION,
        minus_di_14  DOUBLE PRECISION,
        adx_label    TEXT,
        PRIMARY KEY (ticker, trading_date)
    )
    """
    migrations = [
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS adx_14 DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS plus_di_14 DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS minus_di_14 DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS adx_label TEXT",
    ]

    with engine.begin() as conn:
        conn.execute(text(create_sql))
        for sql in migrations:
            conn.execute(text(sql))
        conn.execute(text("DELETE FROM indicators"))
        ind_df.to_sql(
            "indicators",
            conn,
            if_exists="append",
            index=False,
            method="multi",
            chunksize=500,
        )

    latest = ind_df.groupby("ticker").tail(1)
    print(f"Đã tính xong chỉ báo cho {len(latest)} mã ({len(ind_df)} dòng).")
    print(
        latest[
            ["ticker", "trading_date", "close", "rsi_14", "mfi_14", "cmf_20", "adx_14", "adx_label"]
        ]
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
