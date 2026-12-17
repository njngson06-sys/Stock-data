import gc
import time
import numpy as np
import pandas as pd

from config import (
    ADX_PERIOD,
    ADX_STRONG,
    ADX_WEAK,
    ATR_PERIOD,
    BB_PERIOD,
    BB_STD,
    CMF_INFLOW,
    CMF_OUTFLOW,
    CMF_PERIOD,
    DB_BATCH_SIZE,
    INDICATORS_KEEP_SESSIONS,
    MFI_OVERBOUGHT,
    MFI_OVERSOLD,
    MFI_PERIOD,
    MIN_AVG_VAL_BILLION,
    RSI_OVERBOUGHT,
    RSI_OVERSOLD,
    RSI_PERIOD,
    VERSION,
    get_sector,
    make_engine,
)

FINANCIAL_SECTORS = {"Ngân hàng", "Chứng khoán", "Bảo hiểm & Tài chính"}


# --- HÀM TOÁN HỌC CHỈ BÁO CHUẨN WILDER / TA ---
def wilder_average(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def calc_rsi(close: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = wilder_average(gain, period)
    avg_loss = wilder_average(loss, period)
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    both_zero = (avg_gain == 0) & (avg_loss == 0)
    only_loss_zero = (avg_loss == 0) & (avg_gain > 0)
    rsi = rsi.mask(only_loss_zero, 100.0).mask(both_zero, 50.0)
    return rsi


def calc_mfi(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: int = MFI_PERIOD,
) -> pd.Series:
    tp = (high + low + close) / 3.0
    rmf = tp * volume
    tp_diff = tp.diff()
    pos_mf = rmf.where(tp_diff > 0, 0.0)
    neg_mf = rmf.where(tp_diff < 0, 0.0)
    pos_sum = pos_mf.rolling(period, min_periods=period).sum()
    neg_sum = neg_mf.rolling(period, min_periods=period).sum()
    mr = pos_sum / neg_sum.replace(0, np.nan)
    mfi = 100.0 - (100.0 / (1.0 + mr))
    both_zero = (pos_sum == 0) & (neg_sum == 0)
    only_neg_zero = (neg_sum == 0) & (pos_sum > 0)
    mfi = mfi.mask(only_neg_zero, 100.0).mask(both_zero, 50.0)
    return mfi


def calc_cmf(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: int = CMF_PERIOD,
) -> pd.Series:
    hl_range = (high - low).replace(0, np.nan)
    mfm = ((close - low) - (high - close)) / hl_range
    mfm = mfm.fillna(0.0)
    mfv = mfm * volume
    vol_sum = volume.rolling(period, min_periods=period).sum().replace(0, np.nan)
    return mfv.rolling(period, min_periods=period).sum() / vol_sum


def calc_atr(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = ATR_PERIOD
) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return wilder_average(tr, period)


def calc_adx(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = ADX_PERIOD
) -> tuple:
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=high.index,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=high.index,
    )

    atr = wilder_average(tr, period).replace(0, np.nan)
    plus_di = 100.0 * wilder_average(plus_dm, period) / atr
    minus_di = 100.0 * wilder_average(minus_dm, period) / atr
    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    adx = wilder_average(dx, period)
    return adx, plus_di, minus_di


def calc_macd(close: pd.Series, fast: int = 12, slow: int = 26, sig: int = 9) -> tuple:
    ema_f = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_s = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    macd_line = ema_f - ema_s
    sig_line = macd_line.ewm(span=sig, adjust=False, min_periods=sig).mean()
    hist = macd_line - sig_line
    return macd_line, sig_line, hist


def calc_bollinger(
    close: pd.Series, period: int = BB_PERIOD, num_std: float = BB_STD
) -> tuple:
    mid = close.rolling(period, min_periods=period).mean()
    std = close.rolling(period, min_periods=period).std(ddof=0)
    upper = mid + num_std * std
    lower = mid - num_std * std
    band = (upper - lower).replace(0, np.nan)
    pct_b = (close - lower) / band
    width = (upper - lower) / mid.replace(0, np.nan) * 100.0
    return upper, mid, lower, pct_b, width


def _safe_float(v):
    if v is None or pd.isna(v):
        return None
    f = float(v)
    return f if np.isfinite(f) else None


def _badge_from_score(total: float) -> str:
    if total >= 75:
        return "Tích cực mạnh"
    if total >= 60:
        return "Tích cực"
    if total >= 45:
        return "Trung tính"
    if total >= 30:
        return "Thận trọng"
    return "Tiêu cực"


def _arr_badge(scores: np.ndarray) -> np.ndarray:
    return np.select(
        [scores >= 75, scores >= 60, scores >= 45, scores >= 30],
        ["Tích cực mạnh", "Tích cực", "Trung tính", "Thận trọng"],
        default="Tiêu cực",
    )


# --- VECTORIZED SCORING 4 TRỤ CỘT KỸ THUẬT (NHANH GẤP ~50X CHO 1.600+ MÃ) ---
def score_pillars_vectorized(df: pd.DataFrame) -> pd.DataFrame:
    """Tính đồng loạt 4 trụ cột (mỗi trụ 0..25), tổng 0..100 bằng NumPy."""
    n = len(df)
    close = df["close"].to_numpy(dtype=np.float64, na_value=np.nan)
    ma20 = df["ma20"].to_numpy(dtype=np.float64, na_value=np.nan)
    ma50 = df["ma50"].to_numpy(dtype=np.float64, na_value=np.nan)
    ma200 = df["ma200"].to_numpy(dtype=np.float64, na_value=np.nan)
    adx = df["adx_14"].to_numpy(dtype=np.float64, na_value=np.nan)
    pdi = df["plus_di_14"].to_numpy(dtype=np.float64, na_value=np.nan)
    mdi = df["minus_di_14"].to_numpy(dtype=np.float64, na_value=np.nan)
    rsi = df["rsi_14"].to_numpy(dtype=np.float64, na_value=np.nan)
    mfi = df["mfi_14"].to_numpy(dtype=np.float64, na_value=np.nan)
    cmf = df["cmf_20"].to_numpy(dtype=np.float64, na_value=np.nan)
    vr = df["vol_ratio"].to_numpy(dtype=np.float64, na_value=np.nan)
    p1d = df["pct_1d"].to_numpy(dtype=np.float64, na_value=np.nan)
    macd = df["macd"].to_numpy(dtype=np.float64, na_value=np.nan)
    msig = df["macd_signal"].to_numpy(dtype=np.float64, na_value=np.nan)
    mhist = df["macd_hist"].to_numpy(dtype=np.float64, na_value=np.nan)
    mhist_prev = df["macd_hist_prev"].to_numpy(dtype=np.float64, na_value=np.nan)
    bb_b = df["bb_pct_b"].to_numpy(dtype=np.float64, na_value=np.nan)
    rs20 = df["rs_20d"].to_numpy(dtype=np.float64, na_value=np.nan)
    rs60 = df["rs_60d"].to_numpy(dtype=np.float64, na_value=np.nan)
    f52 = df["pct_from_high_52w"].to_numpy(dtype=np.float64, na_value=np.nan)

    # 1. Xu hướng
    t = np.full(n, 12.0)
    ok = np.isfinite(close) & np.isfinite(ma20)
    t += np.where(ok, np.where(close > ma20, 3.0, -3.0), 0.0)
    ok = np.isfinite(close) & np.isfinite(ma50)
    t += np.where(ok, np.where(close > ma50, 3.0, -3.0), 0.0)
    ok = np.isfinite(ma20) & np.isfinite(ma50)
    t += np.where(ok, np.where(ma20 > ma50, 2.5, -2.5), 0.0)
    ok = np.isfinite(close) & np.isfinite(ma200)
    t += np.where(ok, np.where(close > ma200, 2.0, -2.0), 0.0)
    ok = np.isfinite(adx) & np.isfinite(pdi) & np.isfinite(mdi) & (adx >= ADX_WEAK)
    mult = np.where(adx >= ADX_STRONG, 1.0, 0.5)
    t += np.where(ok, np.where(pdi > mdi, 3.0, -3.0) * mult, 0.0)

    # 2. Động lượng
    m = np.full(n, 12.0)
    rsi_ok = np.isfinite(rsi)
    rsi_adj = np.select(
        [
            rsi_ok & (rsi >= 50) & (rsi <= 68),
            rsi_ok & (rsi >= 42) & (rsi < 50),
            rsi_ok & (rsi < RSI_OVERSOLD),
            rsi_ok & (rsi > 78),
            rsi_ok & (rsi > RSI_OVERBOUGHT),
            rsi_ok,
        ],
        [5.0, 1.0, 2.0, -3.0, 1.0, -3.0],
        default=0.0,
    )
    m += rsi_adj
    ok = np.isfinite(macd) & np.isfinite(msig)
    m += np.where(ok, np.where(macd > msig, 4.0, -4.0), 0.0)
    ok = np.isfinite(mhist) & np.isfinite(mhist_prev)
    m += np.where(ok, np.where(mhist > mhist_prev, 2.0, -2.0), 0.0)
    bb_ok = np.isfinite(bb_b)
    m += np.select(
        [
            bb_ok & (bb_b >= 0.55) & (bb_b <= 0.95),
            bb_ok & (bb_b > 1.08),
            bb_ok & (bb_b < 0.0),
        ],
        [2.0, -1.5, -1.0],
        default=0.0,
    )

    # 3. Dòng tiền kỹ thuật
    f = np.full(n, 12.0)
    cmf_ok = np.isfinite(cmf)
    f += np.select(
        [
            cmf_ok & (cmf >= 0.15),
            cmf_ok & (cmf > CMF_INFLOW),
            cmf_ok & (cmf <= -0.15),
            cmf_ok & (cmf < CMF_OUTFLOW),
        ],
        [7.0, 4.5, -7.0, -4.5],
        default=0.0,
    )
    mfi_ok = np.isfinite(mfi)
    f += np.select(
        [
            mfi_ok & (mfi >= 50) & (mfi <= 78),
            mfi_ok & (mfi < MFI_OVERSOLD),
            mfi_ok & (mfi > 85),
            mfi_ok & (mfi < 35),
        ],
        [3.0, 1.5, -2.5, -2.5],
        default=0.0,
    )
    vp_ok = np.isfinite(vr) & np.isfinite(p1d)
    f += np.where(vp_ok & (vr >= 1.4) & (p1d > 0.5), 3.0, 0.0)
    f += np.where(vp_ok & (vr >= 1.4) & (p1d < -0.5), -3.5, 0.0)

    # 4. Sức mạnh tương đối RS & vị thế 52T
    r = np.full(n, 12.0)
    r += np.where(np.isfinite(rs20), np.clip(np.nan_to_num(rs20) * 0.45, -6.0, 6.0), 0.0)
    r += np.where(np.isfinite(rs60), np.clip(np.nan_to_num(rs60) * 0.25, -4.0, 4.0), 0.0)
    f52_ok = np.isfinite(f52)
    r += np.select(
        [f52_ok & (f52 >= -5.0), f52_ok & (f52 >= -15.0), f52_ok & (f52 <= -35.0)],
        [3.0, 1.0, -3.0],
        default=0.0,
    )

    st = np.clip(np.rint(t), 0, 25).astype(np.int64)
    sm = np.clip(np.rint(m), 0, 25).astype(np.int64)
    sf = np.clip(np.rint(f), 0, 25).astype(np.int64)
    sr = np.clip(np.rint(r), 0, 25).astype(np.int64)
    total = st + sm + sf + sr

    # Nhãn chỉ báo vectorized
    rsi_lbl = np.select(
        [~np.isfinite(rsi), rsi >= RSI_OVERBOUGHT, rsi <= RSI_OVERSOLD],
        ["thiếu dữ liệu", "quá mua", "quá bán"],
        default="trung tính",
    )
    mfi_lbl = np.select(
        [~np.isfinite(mfi), mfi >= MFI_OVERBOUGHT, mfi <= MFI_OVERSOLD],
        ["thiếu dữ liệu", "quá mua", "quá bán"],
        default="trung tính",
    )
    cmf_lbl = np.select(
        [~np.isfinite(cmf), cmf > CMF_INFLOW, cmf < CMF_OUTFLOW],
        ["thiếu dữ liệu", "dòng tiền vào", "dòng tiền ra"],
        default="trung tính",
    )
    adx_ok = np.isfinite(adx) & np.isfinite(pdi) & np.isfinite(mdi)
    adx_lbl = np.select(
        [
            ~adx_ok,
            adx_ok & (adx >= ADX_STRONG) & (pdi >= mdi),
            adx_ok & (adx >= ADX_STRONG) & (pdi < mdi),
            adx_ok & (adx >= ADX_WEAK),
        ],
        ["thiếu dữ liệu", "xu hướng tăng", "xu hướng giảm", "xu hướng yếu"],
        default="đi ngang",
    )

    return pd.DataFrame(
        {
            "rsi_label": rsi_lbl,
            "mfi_label": mfi_lbl,
            "cmf_label": cmf_lbl,
            "adx_label": adx_lbl,
            "score_trend": st,
            "score_momentum": sm,
            "score_flow": sf,
            "score_rs": sr,
            "quant_score": total,
            "signal_badge": _arr_badge(total),
        },
        index=df.index,
    )


def score_pillars(row: dict) -> tuple:
    """Wrapper scalar giữ tương thích kiểm thử chéo."""
    tmp = pd.DataFrame([row])
    res = score_pillars_vectorized(tmp).iloc[0]
    return (
        int(res["score_trend"]),
        int(res["score_momentum"]),
        int(res["score_flow"]),
        int(res["score_rs"]),
        int(res["quant_score"]),
        str(res["signal_badge"]),
    )


# --- ĐIỂM CƠ BẢN (0..100) & ĐIỂM DÒNG TIỀN TỔ CHỨC (0..100) ---
def compute_fundamental_score(fund_row: dict, sector: str = "") -> float:
    """Chấm điểm BCTC/Định giá chuẩn hóa 0..100 theo các chỉ số sẵn có."""
    if not fund_row:
        return None
    pts = 0.0
    max_pts = 0.0
    used_metrics = 0

    pe = _safe_float(fund_row.get("pe"))
    pb = _safe_float(fund_row.get("pb"))
    roe = _safe_float(fund_row.get("roe"))
    roa = _safe_float(fund_row.get("roa"))
    rev_g = _safe_float(fund_row.get("rev_growth_yoy"))
    prof_g = _safe_float(fund_row.get("profit_growth_yoy"))
    de = _safe_float(fund_row.get("debt_to_equity"))
    dy = _safe_float(fund_row.get("dividend_yield"))

    if pe is not None:
        used_metrics += 1
        max_pts += 20.0
        if 0 < pe <= 10:
            pts += 20.0
        elif pe <= 15:
            pts += 15.0
        elif pe <= 22:
            pts += 9.0
        elif pe > 22:
            pts += 3.0

    if pb is not None:
        used_metrics += 1
        max_pts += 10.0
        if 0 < pb <= 1.2:
            pts += 10.0
        elif pb <= 2.2:
            pts += 7.0
        elif pb <= 3.5:
            pts += 4.0
        else:
            pts += 1.0

    if roe is not None:
        used_metrics += 1
        max_pts += 22.0
        if roe >= 20:
            pts += 22.0
        elif roe >= 15:
            pts += 17.0
        elif roe >= 10:
            pts += 11.0
        elif roe >= 5:
            pts += 6.0

    if roa is not None:
        used_metrics += 1
        max_pts += 8.0
        if roa >= 8:
            pts += 8.0
        elif roa >= 4:
            pts += 5.0
        elif roa >= 1:
            pts += 2.0

    if rev_g is not None:
        used_metrics += 1
        max_pts += 12.0
        if rev_g >= 20:
            pts += 12.0
        elif rev_g >= 10:
            pts += 8.0
        elif rev_g >= 0:
            pts += 4.0

    if prof_g is not None:
        used_metrics += 1
        max_pts += 13.0
        if prof_g >= 25:
            pts += 13.0
        elif prof_g >= 12:
            pts += 9.0
        elif prof_g >= 0:
            pts += 5.0

    if de is not None:
        used_metrics += 1
        max_pts += 8.0
        if sector in FINANCIAL_SECTORS:
            pts += 5.0
        elif de <= 0.8:
            pts += 8.0
        elif de <= 1.8:
            pts += 5.0
        elif de <= 3.0:
            pts += 2.0

    if dy is not None:
        used_metrics += 1
        max_pts += 7.0
        if dy >= 5:
            pts += 7.0
        elif dy >= 3:
            pts += 5.0
        elif dy >= 1:
            pts += 3.0
        else:
            pts += 1.0

    if used_metrics < 2 or max_pts <= 0:
        return None
    return round(float(np.clip(pts / max_pts * 100.0, 0.0, 100.0)), 1)


def compute_inst_flow_score(
    f5_bn, f20_bn, p5_bn, avg_val_20d
) -> float:
    """Chấm điểm dòng tiền Ngoại & Tự doanh 0..100 (tỷ lệ theo thanh khoản mã)."""
    vals = [_safe_float(f5_bn), _safe_float(f20_bn), _safe_float(p5_bn)]
    if all(v is None for v in vals):
        return None
    liq = max(_safe_float(avg_val_20d) or 0.0, 1.0)
    score = 50.0
    if vals[0] is not None:
        score += float(np.clip(vals[0] / liq * 18.0, -25.0, 25.0))
    if vals[1] is not None:
        score += float(np.clip(vals[1] / (liq * 4.0) * 12.0, -15.0, 15.0))
    if vals[2] is not None:
        score += float(np.clip(vals[2] / liq * 10.0, -10.0, 10.0))
    return round(float(np.clip(score, 0.0, 100.0)), 1)


def compute_composite_score(quant_score, fund_score, inst_score) -> int:
    q = float(quant_score)
    fs = _safe_float(fund_score)
    ins = _safe_float(inst_score)
    if fs is not None and ins is not None:
        total = 0.50 * q + 0.30 * fs + 0.20 * ins
    elif fs is not None:
        total = 0.65 * q + 0.35 * fs
    elif ins is not None:
        total = 0.75 * q + 0.25 * ins
    else:
        total = q
    return int(np.clip(round(total), 0, 100))


# --- NHẬN DIỆN MẪU HÌNH & SINH INSIGHT ---
def detect_patterns(df: pd.DataFrame, idx: int, avg_val_20d=None, f5_bn=None) -> list:
    tags = []
    row = df.iloc[idx]
    close = _safe_float(row["close"])
    vr = _safe_float(row["vol_ratio"])
    prev_h20 = _safe_float(row["prev_high_20d"])
    rsi = _safe_float(row["rsi_14"])
    from_52w = _safe_float(row["pct_from_high_52w"])

    if close is not None and prev_h20 is not None and vr is not None:
        if close > prev_h20 and vr >= 1.5:
            tags.append("Breakout KL")

    if idx >= 3:
        sp_n = _safe_float(row["ma20"] - row["ma50"])
        sp_p = _safe_float(df.iloc[idx - 3]["ma20"] - df.iloc[idx - 3]["ma50"])
        if sp_n is not None and sp_p is not None:
            if sp_p <= 0 < sp_n:
                tags.append("Golden Cross")
            elif sp_p >= 0 > sp_n:
                tags.append("Death Cross")

    if idx >= 5:
        sp200_n = _safe_float(row["ma50"] - row["ma200"])
        sp200_p = _safe_float(df.iloc[idx - 5]["ma50"] - df.iloc[idx - 5]["ma200"])
        if sp200_n is not None and sp200_p is not None:
            if sp200_p <= 0 < sp200_n:
                tags.append("Golden Cross 200")

    if idx >= 2:
        hn = _safe_float(row["macd_hist"])
        hp = _safe_float(df.iloc[idx - 2]["macd_hist"])
        if hn is not None and hp is not None:
            if hp <= 0 < hn:
                tags.append("MACD cắt lên")
            elif hp >= 0 > hn:
                tags.append("MACD cắt xuống")

    bbw_now = _safe_float(row["bb_width"])
    if bbw_now is not None and idx >= 40:
        win = df["bb_width"].iloc[max(0, idx - 119) : idx + 1].dropna()
        if len(win) >= 40 and bbw_now <= float(np.percentile(win, 15)):
            tags.append("Nén BB")

    if rsi is not None and rsi <= RSI_OVERSOLD:
        tags.append("Quá bán RSI")

    if idx >= 45 and rsi is not None and close is not None:
        win_prev = df.iloc[idx - 45 : idx - 10]
        prev_max_c = _safe_float(win_prev["close"].max())
        prev_max_r = _safe_float(win_prev["rsi_14"].max())
        prev_min_c = _safe_float(win_prev["close"].min())
        prev_min_r = _safe_float(win_prev["rsi_14"].min())
        if prev_max_c and prev_max_r and close > prev_max_c and rsi < prev_max_r - 5.0 and rsi > 58:
            tags.append("Phân kỳ âm RSI")
        if prev_min_c and prev_min_r and close < prev_min_c and rsi > prev_min_r + 5.0 and rsi < 42:
            tags.append("Phân kỳ dương RSI")

    if from_52w is not None and from_52w >= -3.0:
        tags.append("Gần đỉnh 52T")

    f5 = _safe_float(f5_bn)
    if f5 is not None:
        thresh = max(5.0, (_safe_float(avg_val_20d) or 0.0) * 0.5)
        if f5 >= thresh:
            tags.append("Ngoại gom mạnh")
        elif f5 <= -thresh:
            tags.append("Ngoại xả mạnh")

    return tags


def build_insight(ticker: str, row: dict, patterns: list) -> str:
    sec = row.get("sector") or get_sector(ticker)
    ex = row.get("exchange") or ""
    ex_txt = f"{ex} · " if ex else ""
    parts = [
        f"{ticker} ({ex_txt}{sec}) — {row['composite_badge']} "
        f"(Tổng hợp {row['composite_score']}/100 | KT {row['quant_score']})."
    ]

    close, ma20, ma50, ma200 = row.get("close"), row.get("ma20"), row.get("ma50"), row.get("ma200")
    if close and ma20 and ma50:
        if close > ma20 > ma50:
            trend = "Cấu trúc tăng ngắn hạn (giá > MA20 > MA50)"
        elif close < ma20 < ma50:
            trend = "Cấu trúc giảm (giá < MA20 < MA50)"
        elif close > ma50:
            trend = "Giữ trên MA50, đang tích lũy quanh MA20"
        else:
            trend = "Cần theo dõi lấy lại MA20/MA50"
        if ma200:
            trend += "; trên MA200" if close > ma200 else "; dưới MA200"
        parts.append(trend + ".")

    if row.get("rsi_14") is not None:
        bits = [f"RSI {row['rsi_14']:.1f} ({row['rsi_label']})"]
        if row.get("adx_14") is not None:
            bits.append(f"ADX {row['adx_14']:.1f} ({row['adx_label']})")
        if row.get("cmf_20") is not None:
            bits.append(f"CMF {row['cmf_20']:+.3f}")
        parts.append(", ".join(bits) + ".")

    # Cơ bản
    f_bits = []
    if row.get("pe") is not None:
        f_bits.append(f"P/E {row['pe']:.1f}x")
    if row.get("pb") is not None:
        f_bits.append(f"P/B {row['pb']:.2f}x")
    if row.get("roe") is not None:
        f_bits.append(f"ROE {row['roe']:.1f}%")
    if f_bits:
        f_sc = f" (điểm CB {row['fundamental_score']:.0f})" if row.get("fundamental_score") is not None else ""
        parts.append(f"Định giá: {', '.join(f_bits)}{f_sc}.")

    # Khối ngoại & Tự doanh
    fn_bits = []
    if row.get("foreign_net_bn") is not None:
        fn_bits.append(f"Ngoại phiên {row['foreign_net_bn']:+.1f} tỷ")
    if row.get("foreign_net_5d_bn") is not None:
        fn_bits.append(f"5P {row['foreign_net_5d_bn']:+.1f} tỷ")
    if row.get("prop_net_5d_bn") is not None:
        fn_bits.append(f"Tự doanh 5P {row['prop_net_5d_bn']:+.1f} tỷ")
    if fn_bits:
        parts.append("Tổ chức: " + ", ".join(fn_bits) + ".")

    # Vùng giá tham chiếu
    ref = []
    if row.get("support_20d"):
        ref.append(f"HT {row['support_20d']:.2f}")
    if row.get("resistance_20d"):
        ref.append(f"KC {row['resistance_20d']:.2f}")
    if row.get("stop_loss_atr"):
        ref.append(f"SL {row['stop_loss_atr']:.2f}")
    if ref:
        parts.append("Vùng tham chiếu: " + " | ".join(ref) + ".")

    if patterns:
        parts.append("Mẫu hình: " + ", ".join(patterns) + ".")
    return " ".join(parts)


# --- XỬ LÝ 1 MÃ CỔ PHIẾU ---
def process_ticker(
    ticker: str,
    group: pd.DataFrame,
    vni_df: pd.DataFrame,
    meta: dict = None,
    fund_row: dict = None,
    flow_ticker_df: pd.DataFrame = None,
) -> pd.DataFrame:
    df = group.sort_values("trading_date").reset_index(drop=True).copy()
    if len(df) < 5:
        return pd.DataFrame()

    meta = meta or {}
    exchange = meta.get("exchange") or "HOSE"
    company_name = meta.get("company_name") or ""
    sector = meta.get("sector") or get_sector(ticker)

    df["ticker"] = ticker
    df["exchange"] = exchange
    df["sector"] = sector
    df["trading_date_str"] = df["trading_date"].astype(str).str.slice(0, 10)

    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["volume"] = df["volume"].fillna(0.0)

    # Giá trị giao dịch trung bình 20 phiên (tỷ VND: close tính bằng nghìn đồng)
    df["val_bn"] = df["close"] * df["volume"] / 1e6
    df["avg_val_20d"] = df["val_bn"].rolling(20, min_periods=5).mean()

    df["ma20"] = df["close"].rolling(20, min_periods=20).mean()
    df["ma50"] = df["close"].rolling(50, min_periods=50).mean()
    df["ma100"] = df["close"].rolling(100, min_periods=100).mean()
    df["ma200"] = df["close"].rolling(200, min_periods=200).mean()

    df["pct_1d"] = df["close"].pct_change(1) * 100.0
    df["pct_5d"] = df["close"].pct_change(5) * 100.0
    df["pct_20d"] = df["close"].pct_change(20) * 100.0
    df["pct_60d"] = df["close"].pct_change(60) * 100.0

    vol_ma20 = df["volume"].rolling(20, min_periods=10).mean().replace(0, np.nan)
    df["vol_ratio"] = df["volume"] / vol_ma20

    df["high_52w"] = df["high"].rolling(250, min_periods=20).max()
    df["low_52w"] = df["low"].rolling(250, min_periods=20).min()
    df["pct_from_high_52w"] = (df["close"] / df["high_52w"].replace(0, np.nan) - 1.0) * 100.0
    df["prev_high_20d"] = df["high"].shift(1).rolling(20, min_periods=20).max()
    df["support_20d"] = df["low"].rolling(20, min_periods=10).min()
    df["resistance_20d"] = df["high"].rolling(20, min_periods=10).max()

    df["rsi_14"] = calc_rsi(df["close"], RSI_PERIOD)
    df["mfi_14"] = calc_mfi(df["high"], df["low"], df["close"], df["volume"], MFI_PERIOD)
    df["cmf_20"] = calc_cmf(df["high"], df["low"], df["close"], df["volume"], CMF_PERIOD)
    df["adx_14"], df["plus_di_14"], df["minus_di_14"] = calc_adx(
        df["high"], df["low"], df["close"], ADX_PERIOD
    )
    df["macd"], df["macd_signal"], df["macd_hist"] = calc_macd(df["close"])
    df["macd_hist_prev"] = df["macd_hist"].shift(1)
    (
        df["bb_upper"], df["bb_mid"], df["bb_lower"], df["bb_pct_b"], df["bb_width"]
    ) = calc_bollinger(df["close"], BB_PERIOD, BB_STD)
    df["atr_14"] = calc_atr(df["high"], df["low"], df["close"], ATR_PERIOD)
    df["atr_pct"] = df["atr_14"] / df["close"].replace(0, np.nan) * 100.0
    df["stop_loss_atr"] = (df["close"] - 2.0 * df["atr_14"]).clip(lower=0.01)
    df["target_atr"] = df["close"] + 3.0 * df["atr_14"]

    risk = (df["close"] - df["stop_loss_atr"]).replace(0, np.nan)
    reward_res = df["resistance_20d"] - df["close"]
    reward = np.where(reward_res > df["close"] * 0.01, reward_res, df["target_atr"] - df["close"])
    df["rr_ratio"] = pd.Series(reward, index=df.index) / risk

    if not vni_df.empty:
        merged_vni = df[["trading_date_str"]].merge(
            vni_df[["trading_date_str", "vni_pct_20d", "vni_pct_60d"]],
            on="trading_date_str",
            how="left",
        )
        df["rs_20d"] = df["pct_20d"].to_numpy() - merged_vni["vni_pct_20d"].to_numpy()
        df["rs_60d"] = df["pct_60d"].to_numpy() - merged_vni["vni_pct_60d"].to_numpy()
    else:
        df["rs_20d"] = np.nan
        df["rs_60d"] = np.nan

    # Làm sạch inf/-inf trước khi chấm điểm
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)

    # Vectorized technical scoring
    scored = score_pillars_vectorized(df)
    for c in scored.columns:
        df[c] = scored[c]

    # Ghép dữ liệu Ngoại/Tự doanh (chuyển VND -> tỷ VND)
    for col in (
        "foreign_net_bn", "foreign_net_5d_bn", "foreign_net_20d_bn",
        "foreign_room_pct", "prop_net_bn", "prop_net_5d_bn",
    ):
        df[col] = np.nan

    if flow_ticker_df is not None and not flow_ticker_df.empty:
        fl = flow_ticker_df.copy()
        fl["trading_date_str"] = fl["trading_date"].astype(str).str.slice(0, 10)
        fl = fl.drop_duplicates("trading_date_str", keep="last")
        fl_map = df[["trading_date_str"]].merge(
            fl[[
                "trading_date_str", "foreign_net_val", "foreign_net_val_5d",
                "foreign_net_val_20d", "foreign_room_pct", "prop_net_val", "prop_net_val_5d",
            ]],
            on="trading_date_str",
            how="left",
        )
        df["foreign_net_bn"] = fl_map["foreign_net_val"].to_numpy(dtype=np.float64) / 1e9
        df["foreign_net_5d_bn"] = fl_map["foreign_net_val_5d"].to_numpy(dtype=np.float64) / 1e9
        df["foreign_net_20d_bn"] = fl_map["foreign_net_val_20d"].to_numpy(dtype=np.float64) / 1e9
        df["foreign_room_pct"] = fl_map["foreign_room_pct"].to_numpy(dtype=np.float64)
        df["prop_net_bn"] = fl_map["prop_net_val"].to_numpy(dtype=np.float64) / 1e9
        df["prop_net_5d_bn"] = fl_map["prop_net_val_5d"].to_numpy(dtype=np.float64) / 1e9

        # Nếu phiên mới nhất của giá chưa có flow khớp ngày (ví dụ snapshot SSI chạy trước/sau),
        # gắn snapshot flow gần nhất vào dòng cuối nếu cách <= 5 ngày lịch
        if pd.isna(df.at[len(df) - 1, "foreign_net_bn"]) and pd.isna(df.at[len(df) - 1, "prop_net_bn"]):
            last_fl = fl.sort_values("trading_date_str").iloc[-1]
            try:
                gap = (
                    pd.to_datetime(df.at[len(df) - 1, "trading_date_str"])
                    - pd.to_datetime(last_fl["trading_date_str"])
                ).days
            except Exception:
                gap = 99
            if 0 <= gap <= 5:
                li = len(df) - 1
                df.at[li, "foreign_net_bn"] = (_safe_float(last_fl.get("foreign_net_val")) / 1e9) if _safe_float(last_fl.get("foreign_net_val")) is not None else np.nan
                df.at[li, "foreign_net_5d_bn"] = (_safe_float(last_fl.get("foreign_net_val_5d")) / 1e9) if _safe_float(last_fl.get("foreign_net_val_5d")) is not None else np.nan
                df.at[li, "foreign_net_20d_bn"] = (_safe_float(last_fl.get("foreign_net_val_20d")) / 1e9) if _safe_float(last_fl.get("foreign_net_val_20d")) is not None else np.nan
                df.at[li, "foreign_room_pct"] = _safe_float(last_fl.get("foreign_room_pct")) if _safe_float(last_fl.get("foreign_room_pct")) is not None else np.nan
                df.at[li, "prop_net_bn"] = (_safe_float(last_fl.get("prop_net_val")) / 1e9) if _safe_float(last_fl.get("prop_net_val")) is not None else np.nan
                df.at[li, "prop_net_5d_bn"] = (_safe_float(last_fl.get("prop_net_val_5d")) / 1e9) if _safe_float(last_fl.get("prop_net_val_5d")) is not None else np.nan

    # Cơ bản / BCTC (gắn cùng giá trị snapshot mới nhất lên dòng cuối; các cột lịch sử để NULL tiết kiệm Neon)
    fund_cols = (
        "pe", "pb", "eps", "roe", "roa", "market_cap",
        "rev_growth_yoy", "profit_growth_yoy", "debt_to_equity", "dividend_yield",
        "fundamental_score",
    )
    for col in fund_cols:
        df[col] = np.nan

    fund_score = compute_fundamental_score(fund_row, sector)
    last_i = len(df) - 1
    if fund_row:
        for col in fund_cols[:-1]:
            fv = _safe_float(fund_row.get(col))
            if fv is not None:
                df.at[last_i, col] = fv
    if fund_score is not None:
        df.at[last_i, "fundamental_score"] = fund_score

    # Điểm dòng tiền tổ chức & điểm tổng hợp
    df["inst_flow_score"] = np.nan
    df["composite_score"] = df["quant_score"]
    df["composite_badge"] = df["signal_badge"]

    inst_last = compute_inst_flow_score(
        df.at[last_i, "foreign_net_5d_bn"],
        df.at[last_i, "foreign_net_20d_bn"],
        df.at[last_i, "prop_net_5d_bn"],
        df.at[last_i, "avg_val_20d"],
    )
    if inst_last is not None:
        df.at[last_i, "inst_flow_score"] = inst_last
    comp_last = compute_composite_score(df.at[last_i, "quant_score"], fund_score, inst_last)
    df.at[last_i, "composite_score"] = comp_last
    df.at[last_i, "composite_badge"] = _badge_from_score(comp_last)

    # Phát hiện Breakout KL vectorized cho toàn lịch sử (phục vụ backtest)
    bo_mask = (
        df["close"].notna()
        & df["prev_high_20d"].notna()
        & df["vol_ratio"].notna()
        & (df["close"] > df["prev_high_20d"])
        & (df["vol_ratio"] >= 1.5)
    )
    pat_list = np.where(bo_mask, "Breakout KL", "").tolist()
    n = len(df)
    # Phát hiện đầy đủ mẫu hình cho 20 phiên cuối
    for idx in range(max(0, n - 20), n):
        tags = detect_patterns(
            df,
            idx,
            avg_val_20d=df.at[idx, "avg_val_20d"] if idx == last_i else None,
            f5_bn=df.at[idx, "foreign_net_5d_bn"] if idx == last_i else None,
        )
        pat_list[idx] = ", ".join(tags)
    df["patterns"] = pat_list

    # Insight chi tiết cho dòng mới nhất
    insights = [""] * n
    last_dict = df.iloc[last_i].to_dict()
    last_dict["company_name"] = company_name
    insights[last_i] = build_insight(
        ticker,
        {k: (_safe_float(v) if isinstance(v, (int, float, np.number)) else v) for k, v in last_dict.items()},
        [p.strip() for p in pat_list[last_i].split(",") if p.strip()],
    )
    df["insight_text"] = insights

    out_cols = [
        "ticker", "trading_date", "exchange", "sector", "close", "volume", "avg_val_20d",
        "ma20", "ma50", "ma100", "ma200",
        "pct_1d", "pct_5d", "pct_20d", "pct_60d", "vol_ratio",
        "high_52w", "low_52w", "pct_from_high_52w",
        "support_20d", "resistance_20d", "stop_loss_atr", "target_atr", "rr_ratio",
        "rsi_14", "rsi_label", "mfi_14", "mfi_label", "cmf_20", "cmf_label",
        "adx_14", "plus_di_14", "minus_di_14", "adx_label",
        "macd", "macd_signal", "macd_hist",
        "bb_upper", "bb_mid", "bb_lower", "bb_pct_b", "bb_width",
        "atr_14", "atr_pct", "rs_20d", "rs_60d",
        "pe", "pb", "eps", "roe", "roa", "market_cap",
        "rev_growth_yoy", "profit_growth_yoy", "debt_to_equity", "dividend_yield",
        "foreign_net_bn", "foreign_net_5d_bn", "foreign_net_20d_bn",
        "foreign_room_pct", "prop_net_bn", "prop_net_5d_bn",
        "score_trend", "score_momentum", "score_flow", "score_rs",
        "quant_score", "fundamental_score", "inst_flow_score", "composite_score",
        "signal_badge", "composite_badge", "patterns", "insight_text",
    ]
    return df[out_cols]


# --- TỔNG HỢP THỊ TRƯỜNG & MINI-BACKTEST ---
def classify_regime(breadth_ma20: float, avg_score: float) -> str:
    if breadth_ma20 >= 70 and avg_score >= 60:
        return "Hưng phấn"
    if breadth_ma20 >= 55 and avg_score >= 52:
        return "Tích cực"
    if breadth_ma20 >= 40:
        return "Giằng co"
    if breadth_ma20 >= 25:
        return "Thận trọng"
    return "Phòng thủ"


def build_market_daily_summary(ind_df: pd.DataFrame, vni_df: pd.DataFrame) -> pd.DataFrame:
    if ind_df.empty:
        return pd.DataFrame()

    tmp = ind_df[[
        "ticker", "trading_date", "exchange", "close", "ma20", "ma50", "ma200",
        "quant_score", "rsi_14", "patterns", "foreign_net_bn", "prop_net_bn",
    ]].copy()
    tmp["trading_date_str"] = tmp["trading_date"].astype(str).str.slice(0, 10)
    tmp["above_ma20"] = (tmp["close"] > tmp["ma20"]).astype(int)
    tmp["above_ma50"] = (tmp["close"] > tmp["ma50"]).astype(int)
    tmp["above_ma200"] = (tmp["close"] > tmp["ma200"]).astype(int)
    tmp["is_bull"] = (tmp["quant_score"] >= 60).astype(int)
    tmp["is_neutral"] = ((tmp["quant_score"] >= 45) & (tmp["quant_score"] < 60)).astype(int)
    tmp["is_bear"] = (tmp["quant_score"] < 45).astype(int)
    tmp["is_oversold"] = (tmp["rsi_14"] <= RSI_OVERSOLD).astype(int)
    tmp["is_breakout"] = tmp["patterns"].fillna("").str.contains("Breakout KL").astype(int)
    tmp["is_hose"] = (tmp["exchange"] == "HOSE").astype(int)
    tmp["is_hnx"] = (tmp["exchange"] == "HNX").astype(int)
    tmp["is_upcom"] = (tmp["exchange"] == "UPCOM").astype(int)

    grp = tmp.groupby("trading_date_str", as_index=False).agg(
        trading_date=("trading_date", "first"),
        total_tickers=("ticker", "nunique"),
        hose_count=("is_hose", "sum"),
        hnx_count=("is_hnx", "sum"),
        upcom_count=("is_upcom", "sum"),
        above_ma20=("above_ma20", "sum"),
        above_ma50=("above_ma50", "sum"),
        above_ma200=("above_ma200", "sum"),
        bull_count=("is_bull", "sum"),
        neutral_count=("is_neutral", "sum"),
        bear_count=("is_bear", "sum"),
        oversold_count=("is_oversold", "sum"),
        breakout_count=("is_breakout", "sum"),
        avg_score=("quant_score", "mean"),
        foreign_net_total_bn=("foreign_net_bn", lambda s: s.sum(min_count=1)),
        prop_net_total_bn=("prop_net_bn", lambda s: s.sum(min_count=1)),
    )
    grp["breadth_ma20_pct"] = (
        grp["above_ma20"] / grp["total_tickers"].replace(0, np.nan) * 100.0
    ).round(2)
    grp["avg_score"] = grp["avg_score"].round(2)
    grp["foreign_net_total_bn"] = grp["foreign_net_total_bn"].round(2)
    grp["prop_net_total_bn"] = grp["prop_net_total_bn"].round(2)

    if not vni_df.empty:
        grp = grp.merge(
            vni_df[["trading_date_str", "vni_close", "vni_pct_1d"]],
            on="trading_date_str",
            how="left",
        )
    else:
        grp["vni_close"] = np.nan
        grp["vni_pct_1d"] = np.nan

    grp["regime_label"] = [
        classify_regime(float(b or 0), float(s or 0))
        for b, s in zip(grp["breadth_ma20_pct"].fillna(0), grp["avg_score"].fillna(0))
    ]
    cols = [
        "trading_date", "total_tickers", "hose_count", "hnx_count", "upcom_count",
        "above_ma20", "above_ma50", "above_ma200", "breadth_ma20_pct",
        "bull_count", "neutral_count", "bear_count",
        "oversold_count", "breakout_count", "avg_score",
        "foreign_net_total_bn", "prop_net_total_bn",
        "vni_close", "vni_pct_1d", "regime_label",
    ]
    return grp[cols].sort_values("trading_date").reset_index(drop=True)


def compute_backtest_table(ind_df: pd.DataFrame) -> pd.DataFrame:
    if ind_df.empty:
        return pd.DataFrame()
    df = ind_df[["ticker", "trading_date", "close", "quant_score", "patterns"]].copy()
    df = df.sort_values(["ticker", "trading_date"]).reset_index(drop=True)
    for h in (5, 10, 20):
        fut_close = df.groupby("ticker")["close"].shift(-h)
        df[f"ret_{h}d"] = (fut_close / df["close"].replace(0, np.nan) - 1.0) * 100.0
    df["rn"] = df.groupby("ticker").cumcount()
    df = df[df["rn"] >= 50].copy()

    def _stats(label: str, sub: pd.DataFrame) -> dict:
        row = {"bucket": label}
        for h in (5, 10, 20):
            s = sub[f"ret_{h}d"].replace([np.inf, -np.inf], np.nan).dropna()
            row[f"sample_{h}d"] = int(len(s))
            row[f"avg_ret_{h}d"] = round(float(s.mean()), 2) if len(s) else None
            row[f"win_rate_{h}d"] = round(float((s > 0).mean() * 100.0), 1) if len(s) else None
        return row

    results = [
        _stats("Điểm KT >= 75 (Tích cực mạnh)", df[df["quant_score"] >= 75]),
        _stats("Điểm KT 60 - 74 (Tích cực)", df[(df["quant_score"] >= 60) & (df["quant_score"] < 75)]),
        _stats("Điểm KT 45 - 59 (Trung tính)", df[(df["quant_score"] >= 45) & (df["quant_score"] < 60)]),
        _stats("Điểm KT < 45 (Thận trọng / Tiêu cực)", df[df["quant_score"] < 45]),
        _stats("Mẫu hình Breakout KL", df[df["patterns"].fillna("").str.contains("Breakout KL")]),
    ]
    return pd.DataFrame(results)


# --- GHI NEON POSTGRESQL ---
def _upsert_df(
    conn,
    table: str,
    df: pd.DataFrame,
    cols: list,
    conflict_cols: list,
    page_size: int = DB_BATCH_SIZE,
):
    if df.empty:
        return
    from psycopg2.extras import execute_values

    update_cols = [c for c in cols if c not in conflict_cols]
    col_sql = ", ".join(cols)
    conflict_sql = ", ".join(conflict_cols)
    update_sql = ", ".join(f"{c} = EXCLUDED.{c}" for c in update_cols)
    sql = (
        f"INSERT INTO {table} ({col_sql}) VALUES %s "
        f"ON CONFLICT ({conflict_sql}) DO UPDATE SET {update_sql}"
    )

    int_cols = {
        "volume", "score_trend", "score_momentum", "score_flow", "score_rs",
        "quant_score", "composite_score", "total_tickers", "hose_count",
        "hnx_count", "upcom_count", "above_ma20", "above_ma50", "above_ma200",
        "bull_count", "neutral_count", "bear_count", "oversold_count",
        "breakout_count", "sample_5d", "sample_10d", "sample_20d",
    }
    int_idx = {i for i, c in enumerate(cols) if c in int_cols}

    raw_conn = conn.connection
    total = len(df)
    with raw_conn.cursor() as cur:
        for start in range(0, total, page_size * 5):
            chunk = df[cols].iloc[start : start + page_size * 5]
            records = []
            for row in chunk.itertuples(index=False, name=None):
                vals = []
                for idx_c, v in enumerate(row):
                    if pd.isna(v):
                        vals.append(None)
                    elif idx_c in int_idx:
                        vals.append(int(round(float(v))))
                    else:
                        vals.append(v.item() if hasattr(v, "item") else v)
                records.append(tuple(vals))
            execute_values(cur, sql, records, page_size=page_size)


def save_results(
    engine,
    ind_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    bt_df: pd.DataFrame,
):
    from sqlalchemy import text

    create_ind = """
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
    )
    """

    ind_migrations = [
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS exchange TEXT",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS avg_val_20d DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS pe DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS pb DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS eps DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS roe DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS roa DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS market_cap DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS rev_growth_yoy DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS profit_growth_yoy DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS debt_to_equity DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS dividend_yield DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS foreign_net_bn DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS foreign_net_5d_bn DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS foreign_net_20d_bn DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS foreign_room_pct DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS prop_net_bn DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS prop_net_5d_bn DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS fundamental_score DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS inst_flow_score DOUBLE PRECISION",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS composite_score INTEGER",
        "ALTER TABLE indicators ADD COLUMN IF NOT EXISTS composite_badge TEXT",
    ]

    create_summary = """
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
    )
    """

    sum_migrations = [
        "ALTER TABLE market_daily_summary ADD COLUMN IF NOT EXISTS hose_count INTEGER",
        "ALTER TABLE market_daily_summary ADD COLUMN IF NOT EXISTS hnx_count INTEGER",
        "ALTER TABLE market_daily_summary ADD COLUMN IF NOT EXISTS upcom_count INTEGER",
        "ALTER TABLE market_daily_summary ADD COLUMN IF NOT EXISTS foreign_net_total_bn DOUBLE PRECISION",
        "ALTER TABLE market_daily_summary ADD COLUMN IF NOT EXISTS prop_net_total_bn DOUBLE PRECISION",
    ]

    create_bt = """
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
    )
    """
import re

    def _parse_schema(create_sql: str) -> dict:
        schema = {}
        body = create_sql.split("(", 1)[1].rsplit(")", 1)[0]
        for line in body.splitlines():
            line = line.strip().rstrip(",")
            if not line or line.upper().startswith(
                ("PRIMARY KEY", "UNIQUE", "CHECK", "FOREIGN KEY", "CONSTRAINT")
            ):
                continue
            col, rest = line.split(None, 1)
            dtype = re.split(
                r"\s+(?:NOT\s+NULL|NULL|PRIMARY\s+KEY|DEFAULT|UNIQUE|REFERENCES)\b",
                rest,
                flags=re.I,
            )[0]
            schema[col.lower()] = " ".join(dtype.lower().split())
        return schema

    t0 = time.time()
    with engine.begin() as conn:
        def _ensure_table_schema(tbl: str, create_sql: str):
            expected = _parse_schema(create_sql)
            rows = conn.execute(
                text(
                    "SELECT column_name, data_type FROM information_schema.columns "
                    "WHERE table_schema = 'public' AND table_name = :t"
                ),
                {"t": tbl},
            ).fetchall()
            existing = {
                r[0].lower(): " ".join(str(r[1]).lower().split()) for r in rows
            }

            if existing:
                missing = sorted(set(expected) - set(existing))
                extra = sorted(set(existing) - set(expected))
                mismatched = sorted(
                    c
                    for c in (set(expected) & set(existing))
                    if expected[c] != existing[c]
                )
                if missing or extra or mismatched:
                    print(
                        f"Nâng cấp schema bảng {tbl} lên {VERSION} "
                        f"(thiếu={len(missing)}, dư={len(extra)}, lệch_kiểu={len(mismatched)}) -> tạo lại."
                    )
                    if missing:
                        print(f"  + Cột thiếu (tối đa 10): {missing[:10]}")
                    if extra:
                        print(f"  - Cột dư (tối đa 10): {extra[:10]}")
                    if mismatched:
                        print(
                            f"  ~ Cột lệch kiểu: {[(c, existing[c], expected[c]) for c in mismatched[:10]]}"
                        )
                    conn.execute(text(f"DROP TABLE IF EXISTS {tbl}"))
            conn.execute(text(create_sql))

        _ensure_table_schema("indicators", create_ind)
        _ensure_table_schema("market_daily_summary", create_summary)
        _ensure_table_schema("score_backtest", create_bt)

        # TRUNCATE + INSERT nguyên tử (zero dead-tuple bloat trên Neon Free Tier)
        conn.execute(text("TRUNCATE TABLE indicators"))
        _upsert_df(conn, "indicators", ind_df, list(ind_df.columns), ["ticker", "trading_date"])

        if not summary_df.empty:
            conn.execute(text("TRUNCATE TABLE market_daily_summary"))
            _upsert_df(
                conn, "market_daily_summary", summary_df,
                list(summary_df.columns), ["trading_date"],
            )

        if not bt_df.empty:
            conn.execute(text("TRUNCATE TABLE score_backtest"))
            _upsert_df(conn, "score_backtest", bt_df, list(bt_df.columns), ["bucket"])

    print(
        f"Đã lưu Neon trong {time.time() - t0:.1f}s: "
        f"indicators={len(ind_df):,} dòng | summary={len(summary_df)} phiên | backtest={len(bt_df)} nhóm."
    )


def main():
    from sqlalchemy import text

    t0 = time.time()
    print(f"=== [{VERSION}] TRẠM 2 — TÍNH CHỈ BÁO, BCTC, KHỐI NGOẠI & BACKTEST ===")
    engine = make_engine()

    with engine.connect() as conn:
        prices = pd.read_sql(
            "SELECT ticker, trading_date, open, high, low, close, volume "
            "FROM daily_prices ORDER BY ticker, trading_date",
            conn,
        )
        # Bảng tùy chọn: đọc an toàn kể cả khi nâng cấp từ V3.0
        def _safe_read(tbl: str, sql: str) -> pd.DataFrame:
            try:
                ok = conn.execute(text(f"SELECT to_regclass('public.{tbl}') IS NOT NULL")).scalar()
                if not ok:
                    return pd.DataFrame()
                return pd.read_sql(sql, conn)
            except Exception:
                return pd.DataFrame()

        vni_df = _safe_read(
            "market_benchmarks",
            "SELECT trading_date, close FROM market_benchmarks "
            "WHERE symbol = 'VNINDEX' ORDER BY trading_date",
        )
        univ_df = _safe_read(
            "stock_universe",
            "SELECT ticker, exchange, company_name, sector FROM stock_universe",
        )
        fund_df = _safe_read("stock_fundamentals", "SELECT * FROM stock_fundamentals")
        flow_df = _safe_read(
            "foreign_proprietary_flow",
            "SELECT ticker, trading_date, foreign_net_val, foreign_net_val_5d, "
            "foreign_net_val_20d, foreign_room_pct, prop_net_val, prop_net_val_5d "
            "FROM foreign_proprietary_flow ORDER BY ticker, trading_date",
        )

    if prices.empty:
        print("LỖI: Bảng daily_prices trống.")
        return

    if not vni_df.empty:
        vni_df["trading_date_str"] = vni_df["trading_date"].astype(str).str.slice(0, 10)
        vni_df["close"] = pd.to_numeric(vni_df["close"], errors="coerce")
        vni_df["vni_close"] = vni_df["close"]
        vni_df["vni_pct_1d"] = vni_df["close"].pct_change(1) * 100.0
        vni_df["vni_pct_20d"] = vni_df["close"].pct_change(20) * 100.0
        vni_df["vni_pct_60d"] = vni_df["close"].pct_change(60) * 100.0

    meta_map = (
        univ_df.drop_duplicates("ticker").set_index("ticker").to_dict("index")
        if not univ_df.empty else {}
    )
    fund_map = (
        fund_df.drop_duplicates("ticker").set_index("ticker").to_dict("index")
        if not fund_df.empty else {}
    )
    flow_groups = (
        {tk: grp for tk, grp in flow_df.groupby("ticker", sort=False)}
        if not flow_df.empty else {}
    )

    print(
        f"  Đầu vào: {prices['ticker'].nunique()} mã ({len(prices):,} dòng giá) | "
        f"BCTC={len(fund_map)} mã | Flow={len(flow_groups)} mã."
    )

    chunks = []
    skipped_liq = 0
    for ticker, grp in prices.groupby("ticker", sort=True):
        res = process_ticker(
            ticker,
            grp,
            vni_df,
            meta=meta_map.get(ticker),
            fund_row=fund_map.get(ticker),
            flow_ticker_df=flow_groups.get(ticker),
        )
        if res.empty:
            continue
        if MIN_AVG_VAL_BILLION > 0:
            last_liq = _safe_float(res["avg_val_20d"].iloc[-1]) or 0.0
            if last_liq < MIN_AVG_VAL_BILLION:
                skipped_liq += 1
                continue
        chunks.append(res)

    del prices, flow_groups
    gc.collect()

    if not chunks:
        print("LỖI: Không tính được chỉ báo cho mã nào.")
        return

    full_ind_df = pd.concat(chunks, ignore_index=True)
    del chunks
    gc.collect()

    # Tính độ rộng thị trường & backtest trên TOÀN BỘ 250 phiên
    summary_df = build_market_daily_summary(full_ind_df, vni_df)
    bt_df = compute_backtest_table(full_ind_df)

    # Tỉa số phiên lưu DB (mặc định 180 phiên cho ALL để an toàn trên Neon Free Tier 0.5 GB)
    if INDICATORS_KEEP_SESSIONS > 0:
        save_ind_df = (
            full_ind_df.sort_values(["ticker", "trading_date"])
            .groupby("ticker", sort=False)
            .tail(INDICATORS_KEEP_SESSIONS)
            .reset_index(drop=True)
        )
    else:
        save_ind_df = full_ind_df

    # Rút gọn chuỗi rỗng thành None tiết kiệm bộ nhớ/dung lượng
    save_ind_df["insight_text"] = save_ind_df["insight_text"].replace("", None)
    save_ind_df["patterns"] = save_ind_df["patterns"].replace("", None)

    print(
        f"  Tính xong {full_ind_df['ticker'].nunique()} mã "
        f"(lọc bỏ thanh khoản thấp: {skipped_liq}) | lưu {len(save_ind_df):,} dòng "
        f"(<= {INDICATORS_KEEP_SESSIONS}P/mã)."
    )

    save_results(engine, save_ind_df, summary_df, bt_df)
    print(f"=== [{VERSION}] Hoàn tất Trạm 2 trong {time.time() - t0:.1f}s! ===")


if __name__ == "__main__":
    main()
