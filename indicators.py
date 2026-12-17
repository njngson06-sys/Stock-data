import os
import sys
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

VERSION = "V2.1"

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


def build_quant_insight(row) -> tuple:
    """Chấm điểm Quant (0-100), gắn nhãn hành động và viết nhận định chi tiết."""
    score = 50
    notes = []

    close = row["close"]
    ma20 = row["ma20"]
    ma50 = row["ma50"]
    rsi = row["rsi_14"]
    mfi = row["mfi_14"]
    cmf = row["cmf_20"]
    adx = row["adx_14"]
    p_di = row["plus_di_14"]
    m_di = row["minus_di_14"]
    vol_ratio = row["vol_ratio"]
    pct_1d = row["pct_1d"]

    # 1. Cấu trúc xu hướng giá (MA20, MA50, ADX)
    if pd.notna(close) and pd.notna(ma20) and pd.notna(ma50):
        if close > ma20 and ma20 > ma50:
            score += 15
            notes.append(
                f"Giá ({close:.2f}) duy trì trên cả MA20 ({ma20:.2f}) và MA50 ({ma50:.2f}), xác nhận cấu trúc tăng giá."
            )
        elif close > ma20:
            score += 8
            notes.append(
                f"Giá ({close:.2f}) vượt lên trên MA20 ({ma20:.2f}), bắt đầu nhịp hồi phục ngắn hạn."
            )
        elif close < ma20 and close < ma50:
            score -= 15
            notes.append(
                f"Giá ({close:.2f}) nằm dưới cả MA20 ({ma20:.2f}) và MA50 ({ma50:.2f}), xu hướng ngắn-trung hạn còn yếu."
            )
        else:
            score -= 6
            notes.append(
                f"Giá ({close:.2f}) điều chỉnh dưới MA20 ({ma20:.2f}), đang kiểm định lại vùng hỗ trợ."
            )

    if pd.notna(adx) and pd.notna(p_di) and pd.notna(m_di):
        if adx >= ADX_STRONG:
            if p_di > m_di:
                score += 12
                notes.append(
                    f"Động lực xu hướng tăng mạnh (ADX {adx:.1f}, +DI vượt -DI)."
                )
            else:
                score -= 12
                notes.append(
                    f"Áp lực giảm giá chiếm ưu thế rõ rệt (ADX {adx:.1f}, -DI > +DI)."
                )
        else:
            notes.append(f"Xu hướng chưa rõ nét / đi ngang (ADX {adx:.1f} < 25).")

    # 2. Dòng tiền & Khối lượng (CMF, MFI, Vol Ratio)
    if pd.notna(cmf):
        if cmf > CMF_INFLOW:
            score += 12
            notes.append(f"Dòng tiền lớn mua chủ động tích cực (CMF {cmf:+.3f}).")
        elif cmf < CMF_OUTFLOW:
            score -= 12
            notes.append(f"Dòng tiền có dấu hiệu rút ròng (CMF {cmf:+.3f}).")

    if pd.notna(mfi):
        if mfi >= MFI_OVERBOUGHT:
            notes.append(f"MFI ({mfi:.1f}) ở vùng quá mua dòng tiền.")
        elif mfi <= MFI_OVERSOLD:
            notes.append(f"MFI ({mfi:.1f}) rơi về vùng quá bán dòng tiền.")

    if pd.notna(vol_ratio) and vol_ratio >= 1.3:
        if pd.notna(pct_1d) and pct_1d > 0:
            score += 8
            notes.append(
                f"Thanh khoản bùng nổ gấp {vol_ratio:.1f}x bình quân 20 phiên ủng hộ đà tăng."
            )
        elif pd.notna(pct_1d) and pct_1d < 0:
            score -= 8
            notes.append(
                f"Áp lực bán gia tăng với khối lượng gấp {vol_ratio:.1f}x trung bình 20 phiên."
            )

    # 3. Quá mua / Quá bán (RSI)
    if pd.notna(rsi):
        if rsi >= RSI_OVERBOUGHT:
            score -= 5
            notes.append(
                f"RSI ({rsi:.1f}) đã vào vùng quá mua, cần thận trọng rung lắc chốt lời."
            )
        elif rsi <= RSI_OVERSOLD:
            score += 7
            notes.append(
                f"RSI ({rsi:.1f}) rơi sâu về vùng quá bán, mở ra cơ hội hồi phục kỹ thuật."
            )
        elif 52 <= rsi < 70:
            score += 6
            notes.append(f"Xung lực RSI ({rsi:.1f}) duy trì vùng khỏe mạnh.")

    score = int(max(5, min(98, round(score))))

    if score >= 75:
        signal = "Tín hiệu Mua mạnh"
    elif score >= 60:
        signal = "Tích lũy tích cực"
    elif score >= 45:
        signal = "Trung tính / Quan sát"
    elif score >= 30:
        signal = "Áp lực điều chỉnh"
    else:
        signal = "Rủi ro giảm giá"

    insight_text = (
        " ".join(notes)
        if notes
        else "Chưa đủ dữ liệu lịch sử để tổng hợp nhận định."
    )
    return score, signal, insight_text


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

        df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
        df = df.dropna(subset=["volume"]).reset_index(drop=True)
        if df.empty:
            continue
        df["volume"] = df["volume"].round().astype("int64")

        df["ma20"] = df["close"].rolling(20).mean()
        df["ma50"] = df["close"].rolling(50).mean()
        df["pct_1d"] = (df["close"].pct_change(1) * 100.0).replace(
            [np.inf, -np.inf], np.nan
        )
        df["pct_5d"] = (df["close"].pct_change(5) * 100.0).replace(
            [np.inf, -np.inf], np.nan
        )
        vol_ma20 = df["volume"].rolling(20).mean().replace(0, np.nan)
        df["vol_ratio"] = (df["volume"] / vol_ma20).replace(
            [np.inf, -np.inf], np.nan
        )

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

        insights = df.apply(build_quant_insight, axis=1)
        df["quant_score"] = [x[0] for x in insights]
        df["signal_badge"] = [x[1] for x in insights]
        df["insight_text"] = [x[2] for x in insights]

        for col in [
            "close",
            "ma20",
            "ma50",
            "pct_1d",
            "pct_5d",
            "vol_ratio",
            "rsi_14",
            "mfi_14",
            "adx_14",
            "plus_di_14",
            "minus_di_14",
        ]:
            df[col] = df[col].round(2)
        df["cmf_20"] = df["cmf_20"].round(3)

        results.append(
            df[
                [
                    "ticker",
                    "trading_date",
                    "close",
                    "volume",
                    "ma20",
                    "ma50",
                    "pct_1d",
                    "pct_5d",
                    "vol_ratio",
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
                    "quant_score",
                    "signal_badge",
                    "insight_text",
                ]
            ]
        )

    if not results:
        return pd.DataFrame()
    return pd.concat(results, ignore_index=True)


def run():
    print(f"=== [{VERSION}] BẮT ĐẦU TÍNH CHỈ BÁO & SINH INSIGHT ===")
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
        ticker        TEXT NOT NULL,
        trading_date  DATE NOT NULL,
        close         DOUBLE PRECISION,
        volume        BIGINT,
        ma20          DOUBLE PRECISION,
        ma50          DOUBLE PRECISION,
        pct_1d        DOUBLE PRECISION,
        pct_5d        DOUBLE PRECISION,
        vol_ratio     DOUBLE PRECISION,
        rsi_14        DOUBLE PRECISION,
        rsi_label     TEXT,
        mfi_14        DOUBLE PRECISION,
        mfi_label     TEXT,
        cmf_20        DOUBLE PRECISION,
        cmf_label     TEXT,
        adx_14        DOUBLE PRECISION,
        plus_di_14    DOUBLE PRECISION,
        minus_di_14   DOUBLE PRECISION,
        adx_label     TEXT,
        quant_score   INTEGER,
        signal_badge  TEXT,
        insight_text  TEXT,
        PRIMARY KEY (ticker, trading_date)
    )
    """
    migrations = [
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS volume BIGINT",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS ma20 DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS ma50 DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS pct_1d DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS pct_5d DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS vol_ratio DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS adx_14 DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS plus_di_14 DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS minus_di_14 DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS adx_label TEXT",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS quant_score INTEGER",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS signal_badge TEXT",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS insight_text TEXT",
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

    latest = ind_df.groupby("ticker").tail(1).sort_values("quant_score", ascending=False)
    print(
        f"=== [{VERSION}] Đã tính chỉ báo & sinh Insight cho "
        f"{len(latest)} mã ({len(ind_df)} dòng). ==="
    )
    preview = latest[
        ["ticker", "close", "pct_1d", "quant_score", "signal_badge", "insight_text"]
    ].head(8).copy()
    preview["insight_text"] = preview["insight_text"].str.slice(0, 65) + "..."
    print(preview.to_string(index=False))


if __name__ == "__main__":
    run()
