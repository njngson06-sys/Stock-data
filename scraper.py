import gc
import html
import random
import re
import sys
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import (
    BENCHMARKS,
    DB_BATCH_SIZE,
    FETCH_CALENDAR_DAYS,
    FLOW_HISTORY_DAYS,
    FORCE_FULL_SYNC,
    HEADERS,
    INCREMENTAL_CALENDAR_DAYS,
    KEEP_SESSIONS,
    MARKET_SCOPE,
    MAX_WORKERS,
    NEWS_RETENTION_DAYS,
    RSS_FEEDS,
    RSS_HEADERS,
    SECTOR_MAP,
    TCBS_NEWS_TOP_N,
    VERSION,
    VN_TZ,
    WATCH_LIST,
    get_sector,
    make_engine,
)

OHLCV_COLS = ["trading_date", "open", "high", "low", "close", "volume"]
TICKER_RE = re.compile(r"^[A-Z]{3}$")

# Từ 3 chữ cái tiếng Anh/Việt/tài chính dễ trùng với mã chứng khoán trong bài báo
AMBIGUOUS_TICKERS = {
    "VND", "GAS", "USD", "EUR", "JPY", "GBP", "CNY", "AUD", "CAD", "CHF",
    "GDP", "CPI", "PPI", "PMI", "FDI", "ODA", "VAT", "CIT", "PIT", "TAX",
    "CEO", "CFO", "COO", "CTO", "CIO", "CMO", "HRM", "AGM", "EGM", "BOD",
    "ETF", "IPO", "OTC", "NAV", "EPS", "ROE", "ROA", "ROS", "NIM", "CAR",
    "NPL", "LDR", "CIR", "FED", "ECB", "BOJ", "IMF", "WTO", "FTA", "TPP",
    "EVN", "PVN", "TKV", "VNA", "VTC", "VTV", "HTV", "FPT",
    "THE", "AND", "FOR", "NOT", "BUT", "ALL", "NEW", "TOP", "HOT", "BIG",
    "MAX", "MIN", "PRO", "NET", "ONE", "TWO", "SIX", "TEN", "BUY", "ADD",
    "FIT", "TIP", "HIT", "BIT", "VIP", "WIN", "RUN", "GET", "SET", "OUT",
    "DAY", "MAY", "SAY", "WAY", "PAY", "NOW", "HOW", "WHO", "WHY", "CAN",
    "BAN", "BAO", "CAI", "CHO", "CON", "CUA", "DAT", "DAU", "DEM", "DEN",
    "DIA", "DOI", "DON", "DUA", "GIA", "GOM", "HAI", "HAN", "HAP", "HAY",
    "HET", "HOA", "HOI", "HON", "HOP", "HUT", "KEO", "KHA", "KHI", "KHO",
    "KIM", "LAM", "LAO", "LAY", "LEN", "LOI", "LON", "LUA", "LUU", "MAT",
    "MOI", "MOT", "MUA", "NAM", "NAY", "NEN", "NGO", "NHA", "NHI", "NHO",
    "NHU", "NOI", "NON", "PHU", "QUA", "QUY", "RAM", "RAO", "RUI", "SAN",
    "SAO", "SIN", "SOI", "SUA", "SUN", "TAC", "TAI", "TAM", "TAN", "TAP",
    "TAU", "TAY", "TEN", "TET", "THI", "THO", "THU", "TIE", "TIN", "TOC",
    "TOI", "TON", "TRA", "TRI", "TRO", "TRU", "TUA", "TUI", "VAI", "VAN",
    "VAO", "VAY", "VIE", "VIN", "VOI", "VON", "XAY", "XEM", "XIN", "XUA",
    "OIL", "LOW", "HIG", "MID", "PRE", "SUB", "SEC", "APP", "WEB", "API",
    "BOT", "DOC", "PDF", "CSV", "PNG", "JPG", "XML", "SQL", "AWS", "GCP",
    "USD", "VND", "EUR", "BTC", "ETH", "SOL", "BNB", "XRP", "LTC", "DOT",
}
# Giữ FPT nếu xuất hiện rõ ràng trong tin tức VN (do FPT là mã lớn rất hay nhắc)
AMBIGUOUS_TICKERS.discard("FPT")

WATCH_SET = set(WATCH_LIST)

NEGATION_WORDS = (
    "không", "chưa", "hết", "giảm bớt", "bớt", "thoát", "chấm dứt",
    "ngừng", "không còn", "hạn chế", "đảo chiều từ",
)
POSITIVE_PHRASES = [
    ("tăng mạnh", 2), ("bứt phá", 2), ("vượt đỉnh", 2), ("lãi lớn", 2),
    ("lãi kỷ lục", 2), ("đột biến", 2), ("mua ròng", 2), ("trúng thầu", 2),
    ("nâng hạng", 2), ("tăng trần", 2), ("kỷ lục", 1), ("tích cực", 1),
    ("khởi sắc", 1), ("cổ tức", 1), ("mở rộng", 1), ("tăng trưởng", 1),
    ("hồi phục", 1), ("lợi nhuận tăng", 2), ("hưởng lợi", 1), ("khuyến nghị mua", 2),
    ("tăng vốn", 1), ("vượt kế hoạch", 2), ("tăng điểm", 1), ("hút dòng tiền", 2),
]
NEGATIVE_PHRASES = [
    ("giảm sâu", 2), ("bán tháo", 2), ("thua lỗ", 2), ("lỗ ròng", 2),
    ("bán ròng", 2), ("đình chỉ", 2), ("hủy niêm yết", 3), ("vi phạm", 2),
    ("lao dốc", 2), ("giảm sàn", 2), ("khởi tố", 3), ("phạt tiền", 2),
    ("sụt giảm", 1), ("tiêu cực", 1), ("cảnh báo", 1), ("nợ xấu", 2),
    ("áp lực bán", 1), ("thận trọng", 1), ("suy giảm", 1), ("giảm điểm", 1),
    ("rút ròng", 2), ("kém khả quan", 2), ("bị cắt margin", 2),
]

# Thread-local Session + Circuit breaker dùng chung an toàn đa luồng
_thread_local = threading.local()
_cb_lock = threading.Lock()
_provider_dead_streak = {}
_provider_disabled = set()
DEAD_LIMIT = 4

# Cache ảnh chụp sàn SSI dùng lại cho cả Universe + Khối ngoại fallback (chỉ gọi 3 request)
_ssi_exchange_cache = {}
_ssi_cache_loaded = False


def reset_circuit_breakers():
    with _cb_lock:
        _provider_dead_streak.clear()
        _provider_disabled.clear()


def get_session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        sess = requests.Session()
        retry = Retry(
            total=2,
            backoff_factor=0.6,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset(["GET"]),
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=12, pool_maxsize=12)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _thread_local.session = sess
    return _thread_local.session


def _is_disabled(name: str) -> bool:
    with _cb_lock:
        return name in _provider_disabled


def _record_dead(name: str, status_code: int):
    with _cb_lock:
        streak = _provider_dead_streak.get(name, 0) + 1
        _provider_dead_streak[name] = streak
        if streak >= DEAD_LIMIT and name not in _provider_disabled:
            _provider_disabled.add(name)
            print(
                f"  [{name}] Tự ngắt nguồn trong phiên này "
                f"(HTTP {status_code} liên tiếp {streak} lần)."
            )


def _record_ok(name: str):
    with _cb_lock:
        _provider_dead_streak[name] = 0


def _to_float(val):
    if val is None or val == "" or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _normalize_exchange(raw: str) -> str:
    s = (raw or "").strip().upper()
    if s in ("HOSE", "HSX"):
        return "HOSE"
    if s == "HNX":
        return "HNX"
    if s in ("UPCOM", "UPC", "UPX"):
        return "UPCOM"
    return s or "HOSE"


# --- 1. KHÁM PHÁ TOÀN THỊ TRƯỜNG (HOSE / HNX / UPCOM) ---
def _load_ssi_exchange_snapshots() -> list:
    """Tải 3 snapshot HOSE/HNX/UPCOM từ SSI (1 lần duy nhất, dùng lại cho dòng tiền ngoại)."""
    global _ssi_cache_loaded
    if _ssi_cache_loaded:
        return list(_ssi_exchange_cache.values())
    _ssi_cache_loaded = True

    records = []
    for ex_slug in ("hose", "hnx", "upcom"):
        url = f"https://iboard-query.ssi.com.vn/stock/exchange/{ex_slug}"
        try:
            resp = get_session().get(url, headers=HEADERS, timeout=20)
            if resp.status_code != 200:
                print(f"  [SSI-{ex_slug.upper()}] HTTP {resp.status_code}")
                continue
            payload = resp.json()
            items = payload.get("data") if isinstance(payload, dict) else []
            if not isinstance(items, list):
                continue
            for it in items:
                sym = str(it.get("stockSymbol") or it.get("symbol") or "").strip().upper()
                if not TICKER_RE.match(sym):
                    continue
                stock_type = str(it.get("stockType") or "s").strip().lower()
                if stock_type and stock_type not in ("s", "stock", ""):
                    continue
                it_copy = dict(it)
                it_copy["_exchange"] = ex_slug.upper()
                _ssi_exchange_cache[sym] = it_copy
                records.append(it_copy)
            print(f"  [SSI-{ex_slug.upper()}] Tải được {len(items)} bản ghi.")
        except Exception as exc:
            print(f"  [SSI-{ex_slug.upper()}] Lỗi: {exc}")
    return records


def parse_vndirect_universe(payload: dict) -> list:
    items = payload.get("data") or []
    rows = []
    for it in items:
        sym = str(it.get("code") or "").strip().upper()
        if not TICKER_RE.match(sym):
            continue
        floor = _normalize_exchange(it.get("floor") or it.get("exchange") or "")
        if floor not in ("HOSE", "HNX", "UPCOM"):
            continue
        company = str(
            it.get("companyName") or it.get("shortName") or ""
        ).strip()
        raw_sec = str(
            it.get("industryName") or it.get("sector") or ""
        ).strip()
        rows.append(
            {
                "ticker": sym,
                "exchange": floor,
                "company_name": company[:120],
                "sector": get_sector(sym, raw_sec),
                "is_active": True,
            }
        )
    return rows


def discover_universe(scope: str = MARKET_SCOPE) -> pd.DataFrame:
    """Lấy danh sách cổ phiếu toàn thị trường hoặc TOP100 + dự phòng an toàn."""
    now_str = datetime.now(VN_TZ).strftime("%Y-%m-%d %H:%M")
    meta_by_ticker = {}

    # 1. Thử VNDirect Finfo (nhanh, đầy đủ ngành & tên công ty)
    if scope == "ALL":
        try:
            url = "https://api-finfo.vndirect.com.vn/v4/stocks"
            params = {
                "q": "type:stock~status:listed",
                "size": 3000,
                "fields": "code,floor,companyName,shortName,industryName",
            }
            resp = get_session().get(url, params=params, headers=HEADERS, timeout=25)
            if resp.status_code == 200:
                rows = parse_vndirect_universe(resp.json())
                for r in rows:
                    meta_by_ticker[r["ticker"]] = r
                print(f"  [Universe VNDirect] Tìm thấy {len(rows)} cổ phiếu niêm yết.")
            else:
                print(f"  [Universe VNDirect] HTTP {resp.status_code}")
        except Exception as exc:
            print(f"  [Universe VNDirect] Lỗi: {exc}")

    # 2. Tải SSI exchange snapshot (bổ sung nếu VNDirect thiếu hoặc để dùng cho room ngoại)
    ssi_items = _load_ssi_exchange_snapshots()
    for it in ssi_items:
        sym = str(it.get("stockSymbol") or it.get("symbol") or "").strip().upper()
        ex = _normalize_exchange(it.get("_exchange") or it.get("exchange") or "")
        comp = str(it.get("companyNameVi") or it.get("companyNameEn") or "").strip()
        if sym in meta_by_ticker:
            if not meta_by_ticker[sym]["company_name"] and comp:
                meta_by_ticker[sym]["company_name"] = comp[:120]
        elif scope == "ALL" and ex in ("HOSE", "HNX", "UPCOM"):
            meta_by_ticker[sym] = {
                "ticker": sym,
                "exchange": ex,
                "company_name": comp[:120],
                "sector": get_sector(sym, ""),
                "is_active": True,
            }

    # 3. Đảm bảo toàn bộ WATCH_LIST (101 mã lõi) luôn có mặt
    if scope == "TOP100":
        selected = {}
        for t in WATCH_LIST:
            base = meta_by_ticker.get(t, {})
            selected[t] = {
                "ticker": t,
                "exchange": base.get("exchange") or "HOSE",
                "company_name": base.get("company_name") or "",
                "sector": get_sector(t, base.get("sector", "")),
                "is_active": True,
            }
        meta_by_ticker = selected
    else:
        for t in WATCH_LIST:
            if t not in meta_by_ticker:
                meta_by_ticker[t] = {
                    "ticker": t,
                    "exchange": "HOSE",
                    "company_name": "",
                    "sector": get_sector(t, ""),
                    "is_active": True,
                }

    df = pd.DataFrame(list(meta_by_ticker.values()))
    df["updated_at"] = now_str
    df = df.sort_values(["exchange", "ticker"]).reset_index(drop=True)
    counts = df["exchange"].value_counts().to_dict()
    print(f"  => Tổng danh sách theo dõi ({scope}): {len(df)} mã | Theo sàn: {counts}")
    return df


# --- 2. TIN TỨC & CẢM XÚC TIẾNG VIỆT ---
def classify_sentiment(text_str: str) -> str:
    lower = (text_str or "").lower()
    pos = 0
    neg = 0

    for phrase, weight in POSITIVE_PHRASES:
        for m in re.finditer(re.escape(phrase), lower):
            prefix = lower[max(0, m.start() - 18) : m.start()]
            if any(nw in prefix for nw in NEGATION_WORDS):
                neg += weight
            else:
                pos += weight

    for phrase, weight in NEGATIVE_PHRASES:
        for m in re.finditer(re.escape(phrase), lower):
            prefix = lower[max(0, m.start() - 18) : m.start()]
            if any(nw in prefix for nw in NEGATION_WORDS):
                pos += weight
            else:
                neg += weight

    if pos > neg:
        return "Tích cực"
    if neg > pos:
        return "Tiêu cực"
    return "Trung tính"


def clean_html(raw: str) -> str:
    if not raw:
        return ""
    unescaped = html.unescape(raw)
    no_tags = re.sub(r"<[^>]+>", " ", unescaped)
    no_tags = html.unescape(no_tags)
    return re.sub(r"\s+", " ", no_tags).strip()


def extract_tickers(title: str, desc: str, ticker_set: set) -> set:
    """Bóc tách mã an toàn khi mở rộng lên 1.600+ mã (chống trùng từ thường)."""
    found = set()
    combined = f"{title} {desc}"

    # 1. Tiêu đề: chỉ khớp trực tiếp các mã WATCH_LIST không mơ hồ
    for code in re.findall(r"\b[A-Z]{3}\b", title):
        if code in ticker_set and code in WATCH_SET and code not in AMBIGUOUS_TICKERS:
            found.add(code)

    # 2. Toàn thị trường: bắt buộc có ngoặc mã hoặc tiền tố chứng khoán
    for m in re.findall(r"\((?:HOSE:|HNX:|UPCOM:|HSX:)?\s*([A-Z]{3})\)", combined):
        if m in ticker_set:
            found.add(m)

    for m in re.findall(
        r"\b(?:HOSE|HNX|UPCOM|HSX|[Mm]ã|[Cc]ổ phiếu|CP)\s*[:\-]?\s*([A-Z]{3})\b",
        combined,
    ):
        if m in ticker_set and (m in WATCH_SET or m not in AMBIGUOUS_TICKERS):
            if m not in ("VND", "GAS"):
                found.add(m)

    # 3. Xử lý riêng VND & GAS
    if "VND" in ticker_set and (
        re.search(r"\(VND\)", combined)
        or re.search(r"\bVNDirect\b", combined, flags=re.IGNORECASE)
        or re.search(r"\b(?:[Mm]ã|[Cc]ổ phiếu|CP)\s*[:\-]?\s*VND\b", combined)
    ):
        found.add("VND")

    if "GAS" in ticker_set and (
        re.search(r"\(GAS\)", combined)
        or re.search(r"\bPV\s*Gas\b", combined, flags=re.IGNORECASE)
        or re.search(r"\b(?:[Mm]ã|[Cc]ổ phiếu|CP)\s*[:\-]?\s*GAS\b", combined)
    ):
        found.add("GAS")

    return found


def parse_xml_safe(content: bytes) -> ET.Element:
    text_xml = content.decode("utf-8", errors="replace").lstrip("\ufeff")
    text_xml = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text_xml)
    return ET.fromstring(text_xml.encode("utf-8"))


# --- 3. PARSER & THU THẬP GIÁ OHLCV (CÓ ĐỒNG BỘ TĂNG DẦN) ---
def parse_tcbs(payload: dict) -> pd.DataFrame:
    rows = payload.get("data") or []
    if not rows:
        return pd.DataFrame(columns=OHLCV_COLS)
    df = pd.DataFrame(rows)
    df["trading_date"] = df["tradingDate"].astype(str).str.slice(0, 10)
    return df[OHLCV_COLS]


def parse_arrays(payload: dict) -> pd.DataFrame:
    data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
    timestamps = data.get("t") or []
    if not timestamps:
        return pd.DataFrame(columns=OHLCV_COLS)
    dates = (
        pd.to_datetime(timestamps, unit="s", utc=True)
        .tz_convert("Asia/Ho_Chi_Minh")
        .strftime("%Y-%m-%d")
    )
    return pd.DataFrame(
        {
            "trading_date": dates,
            "open": data.get("o", []),
            "high": data.get("h", []),
            "low": data.get("l", []),
            "close": data.get("c", []),
            "volume": data.get("v", []),
        }
    )


PROVIDERS = [
    (
        "vndirect",
        "https://dchart-api.vndirect.com.vn/dchart/history",
        lambda t, a, b, is_b: {"symbol": t, "resolution": "D", "from": a, "to": b},
        parse_arrays,
    ),
    (
        "ssi",
        "https://iboard-api.ssi.com.vn/statistics/charts/history",
        lambda t, a, b, is_b: {"symbol": t, "resolution": "1D", "from": a, "to": b},
        parse_arrays,
    ),
    (
        "tcbs",
        "https://apipubaws.tcbs.com.vn/stock-insight/v1/stock/bars-long-term",
        lambda t, a, b, is_b: {
            "ticker": t,
            "type": "index" if is_b else "stock",
            "resolution": "D",
            "from": a,
            "to": b,
        },
        parse_tcbs,
    ),
]


def fetch_from_provider(name: str, url: str, params: dict, parser) -> pd.DataFrame:
    if _is_disabled(name):
        return pd.DataFrame()
    try:
        resp = get_session().get(url, params=params, headers=HEADERS, timeout=20)
    except requests.RequestException:
        return pd.DataFrame()

    if resp.status_code != 200:
        if resp.status_code in (404, 410):
            _record_dead(name, resp.status_code)
        return pd.DataFrame()

    _record_ok(name)
    try:
        df = parser(resp.json())
    except Exception:
        return pd.DataFrame()
    return df if not df.empty else pd.DataFrame()


def sanitize_ohlcv(
    raw_df: pd.DataFrame, source: str = "", is_benchmark: bool = False
) -> pd.DataFrame:
    """Làm sạch OHLCV, chuẩn hóa đơn vị nghìn đồng cho cổ phiếu & kẹp râu nến lỗi."""
    df = raw_df[OHLCV_COLS].copy()
    for col in OHLCV_COLS[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = (
        df.dropna(subset=["trading_date", "close"])
        .query("close > 0")
        .drop_duplicates("trading_date", keep="last")
        .sort_values("trading_date")
        .tail(KEEP_SESSIONS)
        .reset_index(drop=True)
    )
    if df.empty:
        return df

    # Chuẩn hóa TCBS (trả về VND) -> nghìn đồng giống VNDirect/SSI
    if not is_benchmark:
        med_close = float(df["close"].median())
        if source == "tcbs" and med_close > 500:
            for col in ("open", "high", "low", "close"):
                df[col] = df[col] / 1000.0
        elif med_close > 3000:
            for col in ("open", "high", "low", "close"):
                df[col] = df[col] / 1000.0

    df["open"] = df["open"].where(df["open"] > 0, df["close"]).fillna(df["close"])
    df["high"] = df[["open", "high", "close"]].max(axis=1)
    df["low"] = df[["open", "low", "close"]].min(axis=1)
    df["low"] = df["low"].where(df["low"] > 0, df[["open", "close"]].min(axis=1))
    df["volume"] = df["volume"].fillna(0).clip(lower=0).round().astype("int64")
    return df


def load_db_price_state(engine) -> dict:
    """Đọc trạng thái lịch sử hiện có để chạy đồng bộ tăng dần (nhanh gấp 4-5x)."""
    from sqlalchemy import text

    state = {}
    if FORCE_FULL_SYNC:
        return state
    try:
        with engine.connect() as conn:
            exists = conn.execute(
                text(
                    "SELECT to_regclass('public.daily_prices') IS NOT NULL"
                )
            ).scalar()
            if not exists:
                return state
            rows = conn.execute(
                text(
                    """
                    SELECT dp.ticker, stats.cnt, stats.max_d, dp.close
                    FROM (
                        SELECT ticker, COUNT(*) AS cnt, MAX(trading_date) AS max_d
                        FROM daily_prices
                        GROUP BY ticker
                    ) stats
                    JOIN daily_prices dp
                      ON dp.ticker = stats.ticker AND dp.trading_date = stats.max_d
                    """
                )
            ).fetchall()
            for tk, cnt, max_d, last_c in rows:
                state[str(tk)] = {
                    "count": int(cnt),
                    "max_date": str(max_d)[:10],
                    "last_close": _to_float(last_c),
                }
    except Exception as exc:
        print(f"  [Sync State] Bỏ qua kiểm tra lịch sử (sẽ tải full): {exc}")
    return state


def fetch_symbol_ohlcv(
    symbol: str,
    snapshot_date: str,
    is_benchmark: bool = False,
    lookback_days: int = FETCH_CALENDAR_DAYS,
    db_state: dict = None,
) -> tuple:
    """Trả về (DataFrame, used_full_sync: bool)."""
    now_ts = int(time.time())
    start_ts = now_ts - lookback_days * 86400
    time.sleep(random.uniform(0.02, 0.12))

    providers = PROVIDERS[:2] if is_benchmark else PROVIDERS
    used_full = lookback_days >= FETCH_CALENDAR_DAYS

    for name, url, param_fn, parser in providers:
        raw_df = fetch_from_provider(
            name, url, param_fn(symbol, start_ts, now_ts, is_benchmark), parser
        )
        if raw_df.empty:
            continue
        df = sanitize_ohlcv(raw_df, source=name, is_benchmark=is_benchmark)
        if df.empty:
            continue

        # Tự phát hiện chia cổ tức / điều chỉnh giá khi đồng bộ tăng dần
        if not is_benchmark and not used_full and db_state:
            ref_date = db_state.get("max_date")
            ref_close = db_state.get("last_close")
            if ref_date and ref_close and ref_close > 0:
                match = df[df["trading_date"] == ref_date]
                if not match.empty:
                    new_close = float(match["close"].iloc[-1])
                    if abs(new_close / ref_close - 1.0) > 0.025:
                        # Có điều chỉnh giá -> tự tải lại toàn bộ 400 ngày cho riêng mã này
                        full_raw = fetch_from_provider(
                            name,
                            url,
                            param_fn(symbol, now_ts - FETCH_CALENDAR_DAYS * 86400, now_ts, False),
                            parser,
                        )
                        if not full_raw.empty:
                            full_df = sanitize_ohlcv(full_raw, source=name, is_benchmark=False)
                            if not full_df.empty:
                                df = full_df
                                used_full = True

        df["symbol" if is_benchmark else "ticker"] = symbol
        df["source"] = name
        df["snapshot_date"] = snapshot_date
        return df, used_full

    return pd.DataFrame(), used_full


def fetch_universe_parallel(
    symbols: list,
    snapshot_date: str,
    is_benchmark: bool = False,
    db_state_map: dict = None,
):
    frames = []
    failed = []
    inc_cnt = 0
    full_cnt = 0
    label = "CHỈ SỐ" if is_benchmark else "CỔ PHIẾU"
    workers = min(MAX_WORKERS, max(1, len(symbols)))
    today_dt = datetime.strptime(snapshot_date, "%Y-%m-%d").date()

    def _plan_lookback(sym: str) -> int:
        if is_benchmark or not db_state_map or FORCE_FULL_SYNC:
            return FETCH_CALENDAR_DAYS
        st = db_state_map.get(sym)
        if not st:
            return FETCH_CALENDAR_DAYS
        try:
            max_dt = datetime.strptime(st["max_date"], "%Y-%m-%d").date()
            gap_days = (today_dt - max_dt).days
        except Exception:
            return FETCH_CALENDAR_DAYS
        if st["count"] >= min(KEEP_SESSIONS - 20, 220) and gap_days <= 14:
            return INCREMENTAL_CALENDAR_DAYS
        return FETCH_CALENDAR_DAYS

    with ThreadPoolExecutor(max_workers=workers) as ex:
        fut_map = {
            ex.submit(
                fetch_symbol_ohlcv,
                sym,
                snapshot_date,
                is_benchmark,
                _plan_lookback(sym),
                (db_state_map or {}).get(sym),
            ): sym
            for sym in symbols
        }
        done = 0
        step_log = 1 if is_benchmark else (25 if len(symbols) <= 150 else 100)
        for fut in as_completed(fut_map):
            sym = fut_map[fut]
            done += 1
            try:
                df, used_full = fut.result()
            except Exception as exc:
                print(f"  [{label}] {sym} lỗi luồng: {exc}")
                failed.append(sym)
                continue

            if df.empty:
                failed.append(sym)
            else:
                frames.append(df)
                if used_full:
                    full_cnt += 1
                else:
                    inc_cnt += 1
                if done == 1 or done % step_log == 0 or done == len(symbols):
                    src = df["source"].iloc[0]
                    print(
                        f"  [{done}/{len(symbols)}] {sym}: OK ({len(df)}P, {src}) "
                        f"| Đạt: {len(frames)}, Lỗi: {len(failed)}, Full/Inc: {full_cnt}/{inc_cnt}"
                    )

    print(
        f"  => Kết thúc tải {label}: đạt {len(frames)}/{len(symbols)} mã "
        f"(Full={full_cnt}, Tăng dần={inc_cnt}, Thiếu={len(failed)})."
    )
    return frames, failed


# --- 4. CƠ BẢN / BCTC (BULK-FIRST: VNDIRECT RATIOS -> TCBS FALLBACK) ---
_VNDIRECT_RATIO_PRIORITY = {
    # Định giá
    "PRICE_TO_EARNINGS": ("pe", 3),
    "PRICE_TO_EARNING": ("pe", 3),
    "PRICE_TO_EARNINGS_RATIO": ("pe", 2),
    "PE": ("pe", 3),
    "P_E": ("pe", 2),
    "PE_TTM": ("pe", 2),
    "PRICE_TO_BOOK": ("pb", 3),
    "PRICE_TO_BOOK_RATIO": ("pb", 2),
    "PB": ("pb", 3),
    "P_B": ("pb", 2),
    # Thu nhập / sinh lời
    "EPS": ("eps", 3),
    "BASIC_EPS": ("eps", 3),
    "EPS_TR": ("eps", 2),
    "EPS_TTM": ("eps", 2),
    "EPS_BASIC": ("eps", 2),
    "EPS_4Q": ("eps", 2),
    "TRAILING_EPS": ("eps", 2),
    "EARNING_PER_SHARE": ("eps", 2),
    "ROE": ("roe", 3),
    "ROAE": ("roe", 2),
    "ROAE_TR_AVG5Q": ("roe", 2),
    "ROAE_TR_AVG4Q": ("roe", 2),
    "ROE_TR_AVG5Q": ("roe", 2),
    "ROE_TTM": ("roe", 2),
    "ROE_AVG": ("roe", 1),
    "ROA": ("roa", 3),
    "ROAA": ("roa", 2),
    "ROAA_TR_AVG5Q": ("roa", 2),
    "ROAA_TR_AVG4Q": ("roa", 2),
    "ROA_TR_AVG5Q": ("roa", 2),
    "ROA_TTM": ("roa", 2),
    "ROA_AVG": ("roa", 1),
    # Vốn hóa & Đòn bẩy & Cổ tức
    "MARKETCAP": ("market_cap", 3),
    "MARKET_CAP": ("market_cap", 3),
    "MARKET_CAPITALIZATION": ("market_cap", 2),
    "MKT_CAP": ("market_cap", 2),
    "DEBT_TO_EQUITY": ("debt_to_equity", 3),
    "DE_RATIO": ("debt_to_equity", 2),
    "TOTAL_DEBT_TO_EQUITY": ("debt_to_equity", 2),
    "DEBT_EQUITY": ("debt_to_equity", 2),
    "DEBT_ON_EQUITY": ("debt_to_equity", 2),
    "TOTAL_DEBT_ON_EQUITY": ("debt_to_equity", 2),
    "DIVIDEND_YIELD": ("dividend_yield", 3),
    "DIV_YIELD": ("dividend_yield", 2),
    "CASH_DIVIDEND_YIELD": ("dividend_yield", 2),
    # Tăng trưởng YoY
    "NET_SALES_GROWTH_YOY": ("rev_growth_yoy", 3),
    "REVENUE_GROWTH_YOY": ("rev_growth_yoy", 3),
    "REV_GROWTH_YOY": ("rev_growth_yoy", 2),
    "NET_REVENUE_GROWTH_YOY": ("rev_growth_yoy", 2),
    "SALES_GROWTH_YOY": ("rev_growth_yoy", 2),
    "NET_SALES_GROWTH_TR": ("rev_growth_yoy", 2),
    "REVENUE_GROWTH_TR": ("rev_growth_yoy", 2),
    "REVENUE_GROWTH": ("rev_growth_yoy", 1),
    "NET_PROFIT_GROWTH_YOY": ("profit_growth_yoy", 3),
    "EARNING_GROWTH_YOY": ("profit_growth_yoy", 2),
    "EARNINGS_GROWTH_YOY": ("profit_growth_yoy", 2),
    "NP_GROWTH_YOY": ("profit_growth_yoy", 2),
    "NPAT_GROWTH_YOY": ("profit_growth_yoy", 2),
    "NET_INCOME_GROWTH_YOY": ("profit_growth_yoy", 2),
    "PROFIT_GROWTH_YOY": ("profit_growth_yoy", 2),
    "NET_PROFIT_GROWTH_TR": ("profit_growth_yoy", 2),
    "NET_PROFIT_GROWTH": ("profit_growth_yoy", 1),
}
_VNDIRECT_RATIO_MAP = {k: v[0] for k, v in _VNDIRECT_RATIO_PRIORITY.items()}
_VNDIRECT_DAILY_COLS = ("pe", "pb", "market_cap", "dividend_yield")
_VNDIRECT_DAILY_CODES = ",".join(
    sorted(k for k, (col, _) in _VNDIRECT_RATIO_PRIORITY.items() if col in _VNDIRECT_DAILY_COLS)
)
_VNDIRECT_PERIOD_CODES = ",".join(
    sorted(k for k, (col, _) in _VNDIRECT_RATIO_PRIORITY.items() if col not in _VNDIRECT_DAILY_COLS)
)
_VNDIRECT_CORE_CODES = (
    "PRICE_TO_EARNINGS,PRICE_TO_BOOK,MARKETCAP,DIVIDEND_YIELD,"
    "EPS,BASIC_EPS,EPS_TR,ROE,ROAE_TR_AVG5Q,ROA,ROAA_TR_AVG5Q,"
    "DEBT_TO_EQUITY,NET_SALES_GROWTH_YOY,NET_PROFIT_GROWTH_YOY"
)
_FUND_PCT_COLS = ("roe", "roa", "rev_growth_yoy", "profit_growth_yoy", "dividend_yield")
_FUND_CORE_COLS = ("pe", "pb", "roe")
_VND_FUND_HEADERS = {
    **HEADERS,
    "Origin": "https://dstock.vndirect.com.vn",
    "Referer": "https://dstock.vndirect.com.vn/",
}
_TCBS_FUND_HEADERS = {
    **HEADERS,
    "Origin": "https://tcinvest.tcbs.com.vn",
    "Referer": "https://tcinvest.tcbs.com.vn/",
}


def _short_body(resp, limit: int = 140) -> str:
    try:
        txt = re.sub(r"\s+", " ", (resp.text or "")).strip()
        return txt[:limit]
    except Exception:
        return ""


def _first_float(mapping: dict, *keys):
    for k in keys:
        if k in mapping:
            val = _to_float(mapping.get(k))
            if val is not None:
                return val
    return None


def _clean_fundamental_row(row: dict) -> dict:
    pe = _to_float(row.get("pe"))
    pb = _to_float(row.get("pb"))
    eps = _to_float(row.get("eps"))
    roe = _to_float(row.get("roe"))
    roa = _to_float(row.get("roa"))
    mcap = _to_float(row.get("market_cap"))
    rev_g = _to_float(row.get("rev_growth_yoy"))
    prof_g = _to_float(row.get("profit_growth_yoy"))
    de = _to_float(row.get("debt_to_equity"))
    dy = _to_float(row.get("dividend_yield"))

    # Loại giá trị ngoại lai vô nghĩa
    if pe is not None and not (-500 <= pe <= 500):
        pe = None
    if pb is not None and not (-50 <= pb <= 100):
        pb = None
    if de is not None and not (0 <= de <= 100):
        de = None
    if dy is not None and not (0 <= dy <= 100):
        dy = None
    if roe is not None and not (-300 <= roe <= 300):
        roe = None
    if roa is not None and not (-200 <= roa <= 200):
        roa = None
    if rev_g is not None and not (-200 <= rev_g <= 1000):
        rev_g = None
    if prof_g is not None and not (-500 <= prof_g <= 2000):
        prof_g = None
    # Vốn hóa lưu theo tỷ VND
    if mcap is not None:
        if mcap <= 0:
            mcap = None
        elif mcap > 1e8:
            mcap = mcap / 1e9

    return {
        **row,
        "pe": pe,
        "pb": pb,
        "eps": eps,
        "roe": roe,
        "roa": roa,
        "market_cap": mcap,
        "rev_growth_yoy": rev_g,
        "profit_growth_yoy": prof_g,
        "debt_to_equity": de,
        "dividend_yield": dy,
    }


def parse_vndirect_ratios(payload: dict, unmatched_codes: set = None) -> dict:
    """Chuyển đổi payload /v4/ratios/latest hoặc /v4/ratios thành dict {ticker: metrics}."""
    if not isinstance(payload, dict):
        return {}
    items = payload.get("data") or []
    if not isinstance(items, list):
        return {}

    grouped = {}
    col_meta = {}  # {ticker: {col: (report_date, priority)}}
    for it in items:
        if not isinstance(it, dict):
            continue
        sym = str(it.get("code") or it.get("symbol") or "").strip().upper()
        if not sym:
            continue
        code = str(it.get("ratioCode") or it.get("ratio_code") or "").strip().upper()
        mapped = _VNDIRECT_RATIO_PRIORITY.get(code)
        if not mapped:
            if unmatched_codes is not None and code:
                unmatched_codes.add(code)
            continue
        col, prio = mapped
        raw_val = it.get("value")
        if raw_val is None:
            raw_val = it.get("ratioValue")
        val = _to_float(raw_val)
        if val is None:
            continue
        rep_date = str(it.get("reportDate") or it.get("report_date") or "")[:10]
        rec = grouped.setdefault(sym, {"ticker": sym, "report_date": ""})
        meta = col_meta.setdefault(sym, {})
        prev = meta.get(col)
        if prev is None or (rep_date, prio) >= prev:
            rec[col] = val
            meta[col] = (rep_date, prio)
            if rep_date and rep_date > rec["report_date"]:
                rec["report_date"] = rep_date
    return grouped


def _merge_fundamental_dicts(dst: dict, src: dict):
    """Gộp bản ghi mới vào dst theo từng cột (chỉ điền cột còn trống, giữ ngày mới nhất)."""
    for k, v in src.items():
        if v is None or v == "":
            continue
        if k == "report_date":
            if str(v) > str(dst.get("report_date") or ""):
                dst["report_date"] = v
            continue
        if k not in dst or dst[k] is None or dst[k] == "":
            dst[k] = v


def parse_tcbs_overview(ticker: str, payload: dict, scale_pct: bool = True) -> dict:
    if not isinstance(payload, dict) or not payload:
        return {}
    if isinstance(payload.get("data"), dict):
        payload = payload["data"]
    rec = {
        "ticker": ticker,
        "pe": _first_float(payload, "pe", "priceToEarning"),
        "pb": _first_float(payload, "pb", "priceToBook"),
        "eps": _first_float(payload, "eps", "earningPerShare"),
        "roe": _first_float(payload, "roe"),
        "roa": _first_float(payload, "roa"),
        "market_cap": _first_float(payload, "marketCap"),
        "rev_growth_yoy": _first_float(payload, "yearRevenueGrowth"),
        "profit_growth_yoy": _first_float(payload, "yearShareHolderIncomeGrowth"),
        "debt_to_equity": _first_float(payload, "debtOnEquity"),
        "dividend_yield": _first_float(payload, "dividend", "dividendYield"),
        "report_date": str(payload.get("lastUpdateDate") or "")[:10],
    }
    if scale_pct:
        # Chế độ gọi trực tiếp: TCBS overview thường trả tỷ lệ dạng thập phân (0.18 = 18%)
        for col in _FUND_PCT_COLS:
            if rec.get(col) is not None:
                rec[col] = rec[col] * 100.0
    if not any(rec.get(k) is not None for k in ("pe", "pb", "roe", "market_cap", "eps")):
        return {}
    return rec


def _normalize_batch_pct_units(records: list, min_samples: int = 10):
    """Phát hiện theo trung vị lô nếu nguồn trả % dưới dạng thập phân (0.15 thay vì 15)."""
    for col in ("roe", "roa", "dividend_yield"):
        vals = [abs(r[col]) for r in records if r.get(col) is not None and r[col] != 0]
        if len(vals) >= min_samples and float(np.median(vals)) < 0.8:
            for r in records:
                if r.get(col) is not None:
                    r[col] = r[col] * 100.0
    for col in ("rev_growth_yoy", "profit_growth_yoy"):
        vals = [abs(r[col]) for r in records if r.get(col) is not None and r[col] != 0]
        if len(vals) >= min_samples and float(np.median(vals)) < 1.2:
            for r in records:
                if r.get(col) is not None:
                    r[col] = r[col] * 100.0


def _vndirect_ratio_strategies(codes_csv: str, ratio_codes: str, cutoff_30d: str, cutoff_540d: str) -> list:
    """Các chiến lược gọi VNDirect theo đúng ràng buộc filter + where + order của /v4/ratios/latest và /v4/ratios."""
    latest_url = "https://api-finfo.vndirect.com.vn/v4/ratios/latest"
    ratios_url = "https://api-finfo.vndirect.com.vn/v4/ratios"
    return [
        (
            "latest_ord_date",
            40,
            [(latest_url, {
                "filter": f"ratioCode:{ratio_codes}",
                "where": f"code:{codes_csv}",
                "order": "reportDate",
                "size": 4000,
            })],
        ),
        (
            "latest_ord_desc",
            40,
            [(latest_url, {
                "filter": f"ratioCode:{ratio_codes}",
                "where": f"code:{codes_csv}",
                "order": "reportDate:desc",
                "size": 4000,
            })],
        ),
        (
            "latest_win_ord_date",
            40,
            [(latest_url, {
                "filter": f"ratioCode:{ratio_codes}",
                "where": f"code:{codes_csv}~reportDate:gt:{cutoff_540d}",
                "order": "reportDate",
                "size": 4000,
            })],
        ),
        (
            "latest_core_ord_date",
            40,
            [(latest_url, {
                "filter": f"ratioCode:{_VNDIRECT_CORE_CODES}",
                "where": f"code:{codes_csv}~reportDate:gt:{cutoff_540d}",
                "order": "reportDate",
                "size": 4000,
            })],
        ),
        (
            "latest_filter_code",
            20,
            [(latest_url, {
                "filter": f"code:{codes_csv}",
                "where": f"reportDate:gt:{cutoff_540d}",
                "order": "reportDate",
                "size": 5000,
            })],
        ),
        (
            "ratios_q_split",
            25,
            [
                (ratios_url, {
                    "q": f"code:{codes_csv}~ratioCode:{_VNDIRECT_DAILY_CODES}~reportDate:gte:{cutoff_30d}",
                    "sort": "reportDate:desc",
                    "size": 4000,
                }),
                (ratios_url, {
                    "q": f"code:{codes_csv}~ratioCode:{_VNDIRECT_PERIOD_CODES}~reportDate:gte:{cutoff_540d}",
                    "sort": "reportDate:desc",
                    "size": 4000,
                }),
            ],
        ),
    ]


def _fetch_vndirect_ratio_page(url: str, params: dict) -> tuple:
    """Trả về (status_code, payload_dict, error_text)."""
    try:
        resp = get_session().get(url, params=params, headers=_VND_FUND_HEADERS, timeout=20)
        if resp.status_code != 200:
            return resp.status_code, {}, _short_body(resp)
        try:
            payload = resp.json()
        except Exception as exc:
            return 200, {}, f"JSON parse error: {exc} | {_short_body(resp)}"
        return 200, payload if isinstance(payload, dict) else {}, ""
    except Exception as exc:
        return 0, {}, str(exc)[:140]


def _execute_vnd_ratio_requests(requests_spec: list, max_pages: int = 5) -> tuple:
    """Thực thi 1 hoặc 2 request (tách daily/quarterly), tự đọc thêm trang. Trả (last_status, items, last_err)."""
    all_items = []
    any_ok = False
    last_status = 0
    last_err = ""
    for url, params in requests_spec:
        status, payload, err = _fetch_vndirect_ratio_page(url, params)
        last_status = status
        if status != 200:
            last_err = err
            continue
        any_ok = True
        items = payload.get("data") if isinstance(payload.get("data"), list) else []
        all_items.extend(items)
        total_pages = int(_to_float(payload.get("totalPages")) or 1)
        if total_pages > 1:
            for pg in range(2, min(total_pages, max_pages) + 1):
                st2, pl2, _ = _fetch_vndirect_ratio_page(url, {**params, "page": pg})
                if st2 != 200:
                    break
                items2 = pl2.get("data") if isinstance(pl2.get("data"), list) else []
                all_items.extend(items2)
    return (200 if any_ok else last_status), all_items, last_err


def fetch_fundamentals(tickers: list) -> pd.DataFrame:
    """Thu thập BCTC/chỉ số cơ bản theo lô (VNDirect /v4/ratios/latest -> /v4/ratios -> TCBS fallback)."""
    now_dt = datetime.now(VN_TZ)
    now_str = now_dt.strftime("%Y-%m-%d %H:%M")
    cutoff_30d = (now_dt - timedelta(days=30)).strftime("%Y-%m-%d")
    cutoff_540d = (now_dt - timedelta(days=540)).strftime("%Y-%m-%d")
    results = {}
    if not tickers:
        return pd.DataFrame()

    ratio_codes = ",".join(sorted(set(_VNDIRECT_RATIO_MAP.keys())))
    ticker_set = set(tickers)

    # 1. Tự động dò cú pháp VNDirect trên lô mẫu (ưu tiên mã thuộc WATCH_LIST để chắc chắn có BCTC)
    probe_tickers = [t for t in tickers if t in WATCH_SET][:10] or tickers[:10]
    probe_set = set(probe_tickers)
    probe_csv = ",".join(probe_tickers)
    chosen_strat = None
    chosen_batch_size = 40
    vnd_merged = {}
    probe_unmatched = set()
    probe_saw_raw_data = False
    fallback_candidate = None  # Lưu lại nếu where=code bị bỏ qua nhưng vẫn chứa mã trong mẫu

    print(f"  -> Đang lấy BCTC / Định giá (VNDirect dò cú pháp trên {len(probe_tickers)} mã mẫu)...")
    for strat_name, bsize, req_spec in _vndirect_ratio_strategies(
        probe_csv, ratio_codes, cutoff_30d, cutoff_540d
    ):
        status, raw_items, err = _execute_vnd_ratio_requests(req_spec, max_pages=2)
        if status != 200:
            print(f"  [Fund VNDirect probe:{strat_name}] HTTP {status}: {err or 'lỗi kết nối'}")
            continue
        if raw_items:
            probe_saw_raw_data = True
        unmatched = set()
        parsed = parse_vndirect_ratios({"data": raw_items}, unmatched_codes=unmatched)
        probe_unmatched.update(unmatched)
        in_probe = sum(1 for tk in parsed if tk in probe_set)
        outside = len(parsed) - in_probe
        print(
            f"  [Fund VNDirect probe:{strat_name}] HTTP 200 | raw={len(raw_items)} dòng "
            f"| khớp={len(parsed)} mã (mẫu={in_probe}/{len(probe_tickers)}, ngoài mẫu={outside})"
        )
        if in_probe > 0 and outside == 0:
            chosen_strat = strat_name
            chosen_batch_size = bsize
            for tk, rec in parsed.items():
                if tk in ticker_set:
                    vnd_merged[tk] = rec
            if unmatched:
                print(
                    f"  [Fund VNDirect] ratioCode chưa ánh xạ mẫu: {sorted(unmatched)[:15]}"
                )
            break
        elif in_probe > 0 and fallback_candidate is None:
            fallback_candidate = (strat_name, bsize, parsed, unmatched)
        elif raw_items:
            sample = raw_items[0] if isinstance(raw_items[0], dict) else {}
            print(
                f"  [Fund VNDirect probe:{strat_name}] Có dữ liệu nhưng chưa khớp mã mẫu/ratioCode. "
                f"Keys={sorted(sample.keys())[:10]} | Chưa ánh xạ={sorted(unmatched)[:15]}"
            )

    if not chosen_strat and fallback_candidate:
        chosen_strat, chosen_batch_size, parsed_fb, unmatched_fb = fallback_candidate
        for tk, rec in parsed_fb.items():
            if tk in ticker_set:
                vnd_merged[tk] = rec
        print(
            f"  [Fund VNDirect] Dùng ứng viên dự phòng '{chosen_strat}' "
            f"(lưu ý API trả kèm mã ngoài lô)."
        )
        if unmatched_fb:
            print(f"  [Fund VNDirect] ratioCode chưa ánh xạ mẫu: {sorted(unmatched_fb)[:15]}")

    if chosen_strat:
        remaining = [t for t in tickers if t not in vnd_merged]
        vnd_batches = [
            remaining[i : i + chosen_batch_size]
            for i in range(0, len(remaining), chosen_batch_size)
        ]
        print(
            f"  -> VNDirect dùng chiến lược '{chosen_strat}' "
            f"(lô {chosen_batch_size} mã, {len(vnd_batches)} lô còn lại)..."
        )
        fail_streak = 0
        logged_err = 0
        for batch in vnd_batches:
            if fail_streak >= DEAD_LIMIT:
                print(f"  [Fund VNDirect] Tự ngắt nguồn do lỗi liên tiếp ({DEAD_LIMIT} lần).")
                break
            codes_csv = ",".join(batch)
            strat_map = {
                name: spec
                for name, _, spec in _vndirect_ratio_strategies(
                    codes_csv, ratio_codes, cutoff_30d, cutoff_540d
                )
            }
            status, raw_items, err = _execute_vnd_ratio_requests(strat_map[chosen_strat], max_pages=5)
            if status != 200:
                fail_streak += 1
                if logged_err < 3:
                    print(f"  [Fund VNDirect] HTTP {status}: {err or 'lỗi kết nối'}")
                    logged_err += 1
                continue
            parsed = parse_vndirect_ratios({"data": raw_items})
            kept = {tk: rec for tk, rec in parsed.items() if tk in ticker_set}
            if kept:
                fail_streak = 0
                for tk, rec in kept.items():
                    _merge_fundamental_dicts(vnd_merged.setdefault(tk, {"ticker": tk}), rec)
            else:
                fail_streak += 1
                if logged_err < 2:
                    print(f"  [Fund VNDirect] Lô trả HTTP 200 nhưng khớp=0 mã (raw={len(raw_items)}).")
                    logged_err += 1
            time.sleep(0.06)
    elif probe_saw_raw_data:
        print(
            "  [Fund VNDirect] Endpoint trả dữ liệu nhưng 0 ratioCode khớp bản đồ V4.0. "
            f"Mẫu mã chưa ánh xạ: {sorted(probe_unmatched)[:20]}"
        )
    else:
        print("  [Fund VNDirect] Không thu được dữ liệu từ cả 6 cú pháp -> chuyển TCBS fallback.")

    if vnd_merged:
        vnd_raw_rows = list(vnd_merged.values())
        _normalize_batch_pct_units(vnd_raw_rows, min_samples=10)
        for rec in vnd_raw_rows:
            rec["source"] = "vndirect"
            rec["updated_at"] = now_str
            results[rec["ticker"]] = _clean_fundamental_row(rec)
        print(f"  [Fund VNDirect] Thu được {len(results)} mã.")

    # 2. TCBS fallback cho mã còn thiếu hoàn toàn hoặc thiếu cả 3 chỉ số lõi (P/E, P/B, ROE)
    def _needs_core(tk: str) -> bool:
        r = results.get(tk)
        if not r:
            return True
        return not any(r.get(k) is not None for k in _FUND_CORE_COLS)

    missing_full = [t for t in tickers if t not in results]
    partial_core = [t for t in tickers if t in results and _needs_core(t)]
    prioritized = (
        [t for t in missing_full if t in WATCH_SET]
        + [t for t in partial_core if t in WATCH_SET]
        + [t for t in missing_full if t not in WATCH_SET]
        + [t for t in partial_core if t not in WATCH_SET]
    )
    to_fetch = prioritized[:200]
    tcbs_raw_rows = []
    if to_fetch:
        print(f"  -> Thử bổ sung BCTC từ TCBS fallback ({len(to_fetch)} mã ưu tiên)...")
        tcbs_streak = 0
        tcbs_logged = 0
        last_err = ""
        for tk in to_fetch:
            if tcbs_streak >= DEAD_LIMIT:
                print(
                    f"  [Fund TCBS fallback] Tự ngắt sau {tcbs_streak} lỗi liên tiếp "
                    f"(lỗi cuối: {last_err})."
                )
                break
            try:
                url = f"https://apipubaws.tcbs.com.vn/tcanalysis/v1/ticker/{tk}/overview"
                resp = get_session().get(url, headers=_TCBS_FUND_HEADERS, timeout=12)
                if resp.status_code != 200:
                    body = _short_body(resp)
                    last_err = f"HTTP {resp.status_code} ({body})"
                    if resp.status_code == 404 and "service not found" in body.lower():
                        tcbs_streak = DEAD_LIMIT
                        print(f"  [Fund TCBS {tk}] {last_err} — endpoint không còn khả dụng, bỏ qua ngay.")
                        continue
                    tcbs_streak += 1
                    if tcbs_logged < 3:
                        print(f"  [Fund TCBS {tk}] {last_err}")
                        tcbs_logged += 1
                    continue
                payload = resp.json()
                rec = parse_tcbs_overview(tk, payload, scale_pct=False)
                if rec:
                    tcbs_streak = 0
                    tcbs_raw_rows.append(rec)
                else:
                    tcbs_streak += 1
                    keys = sorted(payload.keys())[:10] if isinstance(payload, dict) else type(payload).__name__
                    last_err = f"HTTP 200 nhưng không khớp trường (keys={keys})"
                    if tcbs_logged < 3:
                        print(f"  [Fund TCBS {tk}] {last_err}")
                        tcbs_logged += 1
            except Exception as exc:
                tcbs_streak += 1
                last_err = str(exc)[:140]
                if tcbs_logged < 3:
                    print(f"  [Fund TCBS {tk}] Lỗi: {last_err}")
                    tcbs_logged += 1
            time.sleep(0.08)

        if tcbs_raw_rows:
            _normalize_batch_pct_units(tcbs_raw_rows, min_samples=3)
            tcbs_cnt = 0
            for rec in tcbs_raw_rows:
                tk = rec["ticker"]
                cleaned = _clean_fundamental_row({**rec, "source": "tcbs", "updated_at": now_str})
                if tk in results:
                    _merge_fundamental_dicts(results[tk], cleaned)
                else:
                    results[tk] = cleaned
                tcbs_cnt += 1
            print(f"  [Fund TCBS fallback] Bổ sung thành công {tcbs_cnt} mã.")

    if not results:
        print("  [Fund] Không lấy được BCTC mới (sẽ giữ nguyên dữ liệu cũ trong DB nếu có).")
        return pd.DataFrame()

    cols = [
        "ticker", "pe", "pb", "eps", "roe", "roa", "market_cap",
        "rev_growth_yoy", "profit_growth_yoy", "debt_to_equity", "dividend_yield",
        "report_date", "source", "updated_at",
    ]
    df = pd.DataFrame(list(results.values()))
    for c in cols:
        if c not in df.columns:
            df[c] = None
    core_ok = int(df[["pe", "pb", "roe"]].notna().any(axis=1).sum())
    print(f"  [Fund tổng hợp] {len(df)} mã (có ít nhất 1 trong P/E, P/B, ROE: {core_ok} mã).")
    return df[cols].sort_values("ticker").reset_index(drop=True)


# --- 5. KHỐI NGOẠI & TỰ DOANH (BULK-FIRST: VNDIRECT -> SSI SNAPSHOT FALLBACK) ---
def parse_vndirect_foreign(payload: dict) -> list:
    items = payload.get("data") or []
    rows = []
    for it in items:
        sym = str(it.get("code") or "").strip().upper()
        td = str(it.get("tradingDate") or "")[:10]
        if not sym or not td:
            continue
        buy_val = _to_float(it.get("buyVal"))
        sell_val = _to_float(it.get("sellVal"))
        net_val = _to_float(it.get("netVal"))
        if net_val is None and buy_val is not None and sell_val is not None:
            net_val = buy_val - sell_val
        net_vol = _to_float(it.get("netVol"))
        if net_vol is None:
            bv, sv = _to_float(it.get("buyVol")), _to_float(it.get("sellVol"))
            if bv is not None and sv is not None:
                net_vol = bv - sv
        cur_room = _to_float(it.get("currentRoom"))
        tot_room = _to_float(it.get("totalRoom"))
        room_pct = (
            round(cur_room / tot_room * 100.0, 2)
            if cur_room is not None and tot_room is not None and tot_room > 0
            else None
        )
        rows.append(
            {
                "ticker": sym,
                "trading_date": td,
                "foreign_buy_val": buy_val,
                "foreign_sell_val": sell_val,
                "foreign_net_val": net_val,
                "foreign_net_vol": int(round(net_vol)) if net_vol is not None else None,
                "foreign_room_pct": room_pct,
                "source": "vndirect",
            }
        )
    return rows


def parse_vndirect_prop(payload: dict) -> list:
    items = payload.get("data") or []
    rows = []
    for it in items:
        sym = str(it.get("code") or "").strip().upper()
        td = str(it.get("tradingDate") or "")[:10]
        if not sym or not td:
            continue
        net_val = _to_float(it.get("netVal"))
        if net_val is None:
            bv, sv = _to_float(it.get("buyVal")), _to_float(it.get("sellVal"))
            if bv is not None and sv is not None:
                net_val = bv - sv
        net_vol = _to_float(it.get("netVol"))
        if net_vol is None:
            bvo, svo = _to_float(it.get("buyVol")), _to_float(it.get("sellVol"))
            if bvo is not None and svo is not None:
                net_vol = bvo - svo
        rows.append(
            {
                "ticker": sym,
                "trading_date": td,
                "prop_net_val": net_val,
                "prop_net_vol": int(round(net_vol)) if net_vol is not None else None,
            }
        )
    return rows


def parse_ssi_foreign_fallback(trading_date: str) -> list:
    """Trích xuất giao dịch khối ngoại phiên gần nhất từ cache snapshot SSI."""
    if not _ssi_cache_loaded:
        _load_ssi_exchange_snapshots()
    rows = []
    for sym, it in _ssi_exchange_cache.items():
        buy_val = _to_float(it.get("buyForeignValue"))
        sell_val = _to_float(it.get("sellForeignValue"))
        buy_vol = _to_float(it.get("buyForeignQtty"))
        sell_vol = _to_float(it.get("sellForeignQtty"))
        cur_room = _to_float(it.get("currentForeignRoom"))
        tot_room = _to_float(it.get("totalForeignRoom"))
        if buy_val is None and sell_val is None and buy_vol is None and cur_room is None:
            continue
        net_val = (
            (buy_val or 0.0) - (sell_val or 0.0)
            if (buy_val is not None or sell_val is not None)
            else None
        )
        net_vol = (
            int(round((buy_vol or 0.0) - (sell_vol or 0.0)))
            if (buy_vol is not None or sell_vol is not None)
            else None
        )
        room_pct = (
            round(cur_room / tot_room * 100.0, 2)
            if cur_room is not None and tot_room is not None and tot_room > 0
            else None
        )
        rows.append(
            {
                "ticker": sym,
                "trading_date": trading_date,
                "foreign_buy_val": buy_val,
                "foreign_sell_val": sell_val,
                "foreign_net_val": net_val,
                "foreign_net_vol": net_vol,
                "foreign_room_pct": room_pct,
                "source": "ssi",
            }
        )
    return rows


def fetch_foreign_prop_flow(tickers: list, fallback_date: str) -> pd.DataFrame:
    start_date = (datetime.now(VN_TZ) - timedelta(days=FLOW_HISTORY_DAYS)).strftime("%Y-%m-%d")
    batch_size = 80
    batches = [tickers[i : i + batch_size] for i in range(0, len(tickers), batch_size)]

    foreign_rows = []
    prop_rows = []

    # 1. VNDirect Foreigns bulk
    print(f"  -> Đang lấy Khối ngoại & Tự doanh từ {start_date} ({len(batches)} lô)...")
    f_streak = 0
    for batch in batches:
        if f_streak >= DEAD_LIMIT:
            break
        try:
            url = "https://api-finfo.vndirect.com.vn/v4/foreigns"
            params = {
                "q": f"code:{','.join(batch)}~tradingDate:gte:{start_date}",
                "size": 3000,
                "sort": "tradingDate:desc",
            }
            resp = get_session().get(url, params=params, headers=HEADERS, timeout=20)
            if resp.status_code == 200:
                f_streak = 0
                foreign_rows.extend(parse_vndirect_foreign(resp.json()))
            else:
                f_streak += 1
        except Exception:
            f_streak += 1
        time.sleep(0.06)

    # 2. Fallback SSI snapshot nếu VNDirect ngoại trống
    if not foreign_rows:
        foreign_rows = parse_ssi_foreign_fallback(fallback_date)
        if foreign_rows:
            print(f"  [Flow SSI fallback] Thu được {len(foreign_rows)} mã khối ngoại phiên {fallback_date}.")
    else:
        print(f"  [Flow Foreign VNDirect] Thu được {len(foreign_rows):,} dòng.")

    # 3. VNDirect Proprietary bulk
    p_streak = 0
    for batch in batches:
        if p_streak >= DEAD_LIMIT:
            break
        try:
            url = "https://api-finfo.vndirect.com.vn/v4/proprietary_trading"
            params = {
                "q": f"code:{','.join(batch)}~tradingDate:gte:{start_date}",
                "size": 3000,
                "sort": "tradingDate:desc",
            }
            resp = get_session().get(url, params=params, headers=HEADERS, timeout=20)
            if resp.status_code == 200:
                p_streak = 0
                prop_rows.extend(parse_vndirect_prop(resp.json()))
            else:
                p_streak += 1
        except Exception:
            p_streak += 1
        time.sleep(0.06)

    if prop_rows:
        print(f"  [Flow Prop VNDirect] Thu được {len(prop_rows):,} dòng tự doanh.")
    else:
        print("  [Flow Prop] Không có dữ liệu tự doanh khả dụng (bỏ qua an toàn).")

    if not foreign_rows and not prop_rows:
        return pd.DataFrame()

    f_df = pd.DataFrame(foreign_rows) if foreign_rows else pd.DataFrame(
        columns=["ticker", "trading_date", "foreign_buy_val", "foreign_sell_val",
                 "foreign_net_val", "foreign_net_vol", "foreign_room_pct", "source"]
    )
    p_df = pd.DataFrame(prop_rows) if prop_rows else pd.DataFrame(
        columns=["ticker", "trading_date", "prop_net_val", "prop_net_vol"]
    )
    f_df = f_df.drop_duplicates(["ticker", "trading_date"], keep="first")
    p_df = p_df.drop_duplicates(["ticker", "trading_date"], keep="first")

    merged = f_df.merge(p_df, on=["ticker", "trading_date"], how="outer")
    merged["source"] = merged["source"].fillna("vndirect")
    # Chỉ giữ mã thuộc danh sách
    ticker_set = set(tickers)
    merged = merged[merged["ticker"].isin(ticker_set)].copy()
    return merged.reset_index(drop=True)


# --- 6. THU THẬP TIN TỨC ĐA LUỒNG ---
def _fetch_single_rss(source_name: str, feed_url: str, ticker_set: set, now_str: str) -> list:
    rows = []
    try:
        resp = get_session().get(feed_url, headers=RSS_HEADERS, timeout=18)
        if resp.status_code != 200:
            print(f"  [RSS {source_name}] HTTP {resp.status_code}")
            return rows
        root = parse_xml_safe(resp.content)
        items = root.findall(".//item")
        is_atom = False
        if not items:
            items = root.findall(".//{http://www.w3.org/2005/Atom}entry")
            is_atom = bool(items)

        mkt_cnt = 0
        tk_cnt = 0
        for item in items[:35]:
            if is_atom:
                ns = "{http://www.w3.org/2005/Atom}"
                title = clean_html(item.findtext(f"{ns}title", ""))
                link_el = item.find(f"{ns}link")
                link = (link_el.get("href", "") if link_el is not None else "").strip()
                desc = clean_html(
                    item.findtext(f"{ns}summary", "")
                    or item.findtext(f"{ns}content", "")
                )[:300]
                pub_raw = item.findtext(f"{ns}updated", "") or item.findtext(
                    f"{ns}published", ""
                )
                pub_str = pub_raw[:16].replace("T", " ") if pub_raw else now_str
            else:
                title = clean_html(item.findtext("title", ""))
                link = (item.findtext("link", "") or "").strip()
                desc = clean_html(item.findtext("description", ""))[:300]
                pub_raw = item.findtext("pubDate", "")
                try:
                    dt = parsedate_to_datetime(pub_raw).astimezone(VN_TZ)
                    pub_str = dt.strftime("%Y-%m-%d %H:%M")
                except Exception:
                    pub_str = now_str

            if not title or not link:
                continue

            sentiment = classify_sentiment(f"{title} {desc}")
            base = {
                "title": title,
                "summary": desc,
                "url": link,
                "source": source_name,
                "published_at": pub_str,
                "sentiment": sentiment,
                "fetched_at": now_str,
            }
            rows.append({"ticker": "MARKET", **base})
            mkt_cnt += 1
            for code in extract_tickers(title, desc, ticker_set):
                rows.append({"ticker": code, **base})
                tk_cnt += 1
        print(f"  [RSS {source_name}] OK — {mkt_cnt} tin thị trường, {tk_cnt} lượt gắn mã.")
    except Exception as exc:
        print(f"  [RSS {source_name}] Lỗi XML: {exc}")
    return rows


def fetch_all_news(tickers: list) -> pd.DataFrame:
    news_rows = []
    ticker_set = set(tickers)
    now_str = datetime.now(VN_TZ).strftime("%Y-%m-%d %H:%M")

    print("  -> Đang quét song song 5 nguồn RSS tài chính...")
    with ThreadPoolExecutor(max_workers=len(RSS_FEEDS)) as ex:
        futs = [
            ex.submit(_fetch_single_rss, name, url, ticker_set, now_str)
            for name, url in RSS_FEEDS
        ]
        for fut in as_completed(futs):
            news_rows.extend(fut.result())

    # Tin lẻ TCBS chỉ quét tối đa 101 mã lõi (WATCH_LIST) để tránh quá tải API
    core_tickers = [t for t in WATCH_LIST if t in ticker_set][:TCBS_NEWS_TOP_N]
    tcbs_news_cnt = 0
    tcbs_streak = 0
    for ticker in core_tickers:
        if tcbs_streak >= DEAD_LIMIT:
            break
        try:
            url = f"https://apipubaws.tcbs.com.vn/tcanalysis/v1/ticker/{ticker}/activity-news"
            resp = get_session().get(
                url, params={"page": 0, "size": 4}, headers=HEADERS, timeout=10
            )
            if resp.status_code != 200:
                tcbs_streak += 1
                continue
            tcbs_streak = 0
            for it in (resp.json().get("listActivityNews") or []):
                title = clean_html(it.get("title", ""))
                if not title:
                    continue
                pub_raw = str(it.get("publishDate", ""))[:16].replace("T", " ")
                news_id = it.get("id", "")
                link = (
                    f"https://tcinvest.tcbs.com.vn/tc-price/tc-analysis/news-detail/{news_id}"
                    if news_id
                    else f"https://tcinvest.tcbs.com.vn/tc-price/tc-analysis?ticker={ticker}"
                )
                summary = clean_html(it.get("shortContent", ""))[:300]
                news_rows.append(
                    {
                        "ticker": ticker,
                        "title": title,
                        "summary": summary,
                        "url": link,
                        "source": "TCBS",
                        "published_at": pub_raw or now_str,
                        "sentiment": classify_sentiment(f"{title} {summary}"),
                        "fetched_at": now_str,
                    }
                )
                tcbs_news_cnt += 1
        except Exception:
            tcbs_streak += 1

    if tcbs_news_cnt:
        print(f"  [TCBS News] Thu được {tcbs_news_cnt} tin doanh nghiệp.")
    if not news_rows:
        return pd.DataFrame()

    news_df = pd.DataFrame(news_rows)
    return (
        news_df.drop_duplicates(subset=["ticker", "title"], keep="first")
        .sort_values("published_at", ascending=False)
        .reset_index(drop=True)
    )


# --- 7. GHI NEON POSTGRESQL PHÂN LÔ SIÊU NHANH ---
def _upsert_dataframe(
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

    raw_conn = conn.connection
    total = len(df)
    with raw_conn.cursor() as cur:
        for start in range(0, total, page_size * 5):
            chunk = df[cols].iloc[start : start + page_size * 5]
            int_cols = {"volume", "foreign_net_vol", "prop_net_vol"}
            int_idx = [i for i, c in enumerate(cols) if c in int_cols]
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


def describe_connection(engine):
    from sqlalchemy import text

    try:
        with engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT current_user, current_database(), "
                    "has_schema_privilege(current_user, 'public', 'CREATE')"
                )
            ).fetchone()
            print(
                f"Kết nối Neon: role={row[0]} | db={row[1]} | "
                f"Quyền CREATE public: {row[2]}"
            )
    except Exception as exc:
        print(f"Không kiểm tra được thông tin kết nối Neon: {exc}")


def load_to_database(
    engine,
    universe_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    bench_df: pd.DataFrame,
    fund_df: pd.DataFrame,
    flow_df: pd.DataFrame,
    news_df: pd.DataFrame,
):
    from sqlalchemy import text

    ddl_statements = [
        """
        CREATE TABLE IF NOT EXISTS stock_universe (
            ticker       TEXT PRIMARY KEY,
            exchange     TEXT,
            company_name TEXT,
            sector       TEXT,
            is_active    BOOLEAN DEFAULT TRUE,
            updated_at   TEXT
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS daily_prices (
            trading_date  DATE             NOT NULL,
            open          DOUBLE PRECISION,
            high          DOUBLE PRECISION,
            low           DOUBLE PRECISION,
            close         DOUBLE PRECISION,
            volume        BIGINT,
            ticker        TEXT             NOT NULL,
            source        TEXT,
            snapshot_date DATE,
            PRIMARY KEY (ticker, trading_date)
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS market_benchmarks (
            symbol        TEXT             NOT NULL,
            trading_date  DATE             NOT NULL,
            open          DOUBLE PRECISION,
            high          DOUBLE PRECISION,
            low           DOUBLE PRECISION,
            close         DOUBLE PRECISION,
            volume        BIGINT,
            source        TEXT,
            snapshot_date DATE,
            PRIMARY KEY (symbol, trading_date)
        )
        """,
        """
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
        )
        """,
        """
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
        )
        """,
        """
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
        )
        """,
        "ALTER TABLE market_news ADD COLUMN IF NOT EXISTS fetched_at TEXT",
    ]

    t0 = time.time()
    cutoff_news = (datetime.now(VN_TZ) - timedelta(days=NEWS_RETENTION_DAYS)).strftime(
        "%Y-%m-%d"
    )
    cutoff_flow = (datetime.now(VN_TZ) - timedelta(days=FLOW_HISTORY_DAYS + 15)).strftime(
        "%Y-%m-%d"
    )

    with engine.begin() as conn:
        for ddl in ddl_statements:
            conn.execute(text(ddl))

        # 1. Danh mục cổ phiếu toàn thị trường
        if not universe_df.empty:
            _upsert_dataframe(
                conn,
                "stock_universe",
                universe_df,
                ["ticker", "exchange", "company_name", "sector", "is_active", "updated_at"],
                ["ticker"],
            )

        # 2. Giá OHLCV cổ phiếu (phân lô)
        price_cols = [
            "trading_date", "open", "high", "low", "close", "volume",
            "ticker", "source", "snapshot_date",
        ]
        _upsert_dataframe(conn, "daily_prices", prices_df, price_cols, ["ticker", "trading_date"])

        # Tỉa lịch sử quá KEEP_SESSIONS phiên/mã
        conn.execute(
            text(
                f"""
                DELETE FROM daily_prices dp
                USING (
                    SELECT ticker, trading_date
                    FROM (
                        SELECT ticker, trading_date,
                               ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY trading_date DESC) AS rn
                        FROM daily_prices
                    ) ranked
                    WHERE rn > {KEEP_SESSIONS}
                ) old_rows
                WHERE dp.ticker = old_rows.ticker
                  AND dp.trading_date = old_rows.trading_date
                """
            )
        )

        # 3. Chỉ số thị trường
        if not bench_df.empty:
            bench_cols = [
                "symbol", "trading_date", "open", "high", "low", "close", "volume",
                "source", "snapshot_date",
            ]
            _upsert_dataframe(
                conn, "market_benchmarks", bench_df, bench_cols, ["symbol", "trading_date"]
            )
            conn.execute(
                text(
                    f"""
                    DELETE FROM market_benchmarks mb
                    USING (
                        SELECT symbol, trading_date
                        FROM (
                            SELECT symbol, trading_date,
                                   ROW_NUMBER() OVER (PARTITION BY symbol ORDER BY trading_date DESC) AS rn
                            FROM market_benchmarks
                        ) ranked
                        WHERE rn > {KEEP_SESSIONS}
                    ) old_b
                    WHERE mb.symbol = old_b.symbol
                      AND mb.trading_date = old_b.trading_date
                    """
                )
            )

        # 4. Cơ bản / BCTC
        if not fund_df.empty:
            _upsert_dataframe(
                conn,
                "stock_fundamentals",
                fund_df,
                list(fund_df.columns),
                ["ticker"],
            )

        # 5. Khối ngoại & Tự doanh + tính lũy kế 5P / 20P bằng SQL window
        if not flow_df.empty:
            f_cols = [
                "ticker", "trading_date", "foreign_buy_val", "foreign_sell_val",
                "foreign_net_val", "foreign_net_vol", "foreign_room_pct",
                "prop_net_val", "prop_net_vol", "source",
            ]
            for c in f_cols:
                if c not in flow_df.columns:
                    flow_df[c] = None
            _upsert_dataframe(
                conn,
                "foreign_proprietary_flow",
                flow_df[f_cols],
                f_cols,
                ["ticker", "trading_date"],
            )
            conn.execute(
                text("DELETE FROM foreign_proprietary_flow WHERE trading_date < :cutoff"),
                {"cutoff": cutoff_flow},
            )
            conn.execute(
                text(
                    """
                    WITH rolled AS (
                        SELECT
                            ticker,
                            trading_date,
                            SUM(COALESCE(foreign_net_val, 0)) OVER (
                                PARTITION BY ticker ORDER BY trading_date
                                ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
                            ) AS f5,
                            SUM(COALESCE(foreign_net_val, 0)) OVER (
                                PARTITION BY ticker ORDER BY trading_date
                                ROWS BETWEEN 19 PRECEDING AND CURRENT ROW
                            ) AS f20,
                            SUM(COALESCE(prop_net_val, 0)) OVER (
                                PARTITION BY ticker ORDER BY trading_date
                                ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
                            ) AS p5
                        FROM foreign_proprietary_flow
                    )
                    UPDATE foreign_proprietary_flow f
                    SET foreign_net_val_5d  = r.f5,
                        foreign_net_val_20d = r.f20,
                        prop_net_val_5d     = r.p5
                    FROM rolled r
                    WHERE f.ticker = r.ticker
                      AND f.trading_date = r.trading_date
                    """
                )
            )

        # 6. Tin tức tích lũy 14 ngày
        if not news_df.empty:
            news_cols = [
                "ticker", "title", "summary", "url", "source",
                "published_at", "sentiment", "fetched_at",
            ]
            _upsert_dataframe(conn, "market_news", news_df, news_cols, ["ticker", "title"])
        conn.execute(
            text("DELETE FROM market_news WHERE LEFT(published_at, 10) < :cutoff"),
            {"cutoff": cutoff_news},
        )
        total_fund = conn.execute(text("SELECT COUNT(*) FROM stock_fundamentals")).scalar()
        total_news = conn.execute(text("SELECT COUNT(*) FROM market_news")).scalar()

    dt = time.time() - t0
    print(
        f"Đã UPSERT Neon trong {dt:.1f}s: "
        f"universe={len(universe_df)} mã | "
        f"giá mới={len(prices_df):,} dòng | "
        f"BCTC={len(fund_df)} mã (DB={total_fund}) | "
        f"ngoại/tự doanh={len(flow_df):,} dòng | "
        f"kho tin={total_news} bài ({NEWS_RETENTION_DAYS} ngày)."
    )


def main(
    scope: str = None,
    skip_fundamentals: bool = False,
    skip_flow: bool = False,
    skip_news: bool = False,
):
    t_start = time.time()
    use_scope = (scope or MARKET_SCOPE).upper()
    reset_circuit_breakers()
    engine = make_engine()
    describe_connection(engine)
    snapshot_date = datetime.now(VN_TZ).strftime("%Y-%m-%d")

    print(
        f"=== [{VERSION}] TRẠM 1 — ĐỒNG BỘ PHẠM VI '{use_scope}' "
        f"({KEEP_SESSIONS}P, {MAX_WORKERS} luồng, ngày {snapshot_date}) ==="
    )

    # 1. Universe toàn thị trường
    universe_df = discover_universe(use_scope)
    tickers = universe_df["ticker"].tolist()

    # 2. Chỉ số thị trường (4 chỉ số 3 sàn)
    bench_frames, bench_failed = fetch_universe_parallel(
        BENCHMARKS, snapshot_date, is_benchmark=True
    )
    bench_df = pd.concat(bench_frames, ignore_index=True) if bench_frames else pd.DataFrame()
    if bench_failed:
        print(f"Lưu ý chỉ số thiếu: {', '.join(bench_failed)}")

    # 3. OHLCV (đồng bộ tăng dần thông minh)
    db_state_map = load_db_price_state(engine)
    print(f"  -> Đã đọc trạng thái DB cho {len(db_state_map)} mã (dùng để tăng tốc incremental).")
    stock_frames, failed = fetch_universe_parallel(
        tickers, snapshot_date, is_benchmark=False, db_state_map=db_state_map
    )
    if not stock_frames:
        print("LỖI NGHIÊM TRỌNG: Không lấy được giá của bất kỳ cổ phiếu nào.")
        sys.exit(1)

    prices_df = pd.concat(stock_frames, ignore_index=True)
    del stock_frames
    gc.collect()

    ok_tickers = sorted(prices_df["ticker"].unique().tolist())
    latest_td = str(prices_df["trading_date"].max())[:10]

    # 4. Cơ bản / BCTC
    fund_df = pd.DataFrame() if skip_fundamentals else fetch_fundamentals(ok_tickers)

    # 5. Khối ngoại & Tự doanh
    flow_df = pd.DataFrame() if skip_flow else fetch_foreign_prop_flow(ok_tickers, latest_td)

    # 6. Tin tức tài chính
    news_df = pd.DataFrame() if skip_news else fetch_all_news(ok_tickers)

    # 7. Nạp vào Neon
    load_to_database(engine, universe_df, prices_df, bench_df, fund_df, flow_df, news_df)

    src_counts = prices_df.groupby("source")["ticker"].nunique().to_dict()
    print(f"Phân bổ nguồn giá: {src_counts}")
    if failed:
        preview = ", ".join(sorted(failed)[:25])
        suffix = f" (+{len(failed) - 25} mã khác)" if len(failed) > 25 else ""
        print(f"Mã không có dữ liệu ({len(failed)}): {preview}{suffix}")
    # Cho phép thiếu tối đa 25% khi quét toàn sàn UPCOM (nhiều mã đình chỉ/không giao dịch)
    max_fail_ratio = 0.25 if use_scope == "ALL" else 0.15
    if len(failed) > len(tickers) * max_fail_ratio:
        sys.exit(1)

    print(f"=== [{VERSION}] Hoàn tất Trạm 1 trong {time.time() - t_start:.1f}s! ===")


if __name__ == "__main__":
    main()
