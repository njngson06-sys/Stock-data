import html
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import pandas as pd
import requests
from sqlalchemy import create_engine, text

VERSION = "V2.1"

# --- CẤU HÌNH DANH SÁCH MÃ ---
# Ghi chú: Đã giữ lại BCM (lấy tốt từ VNDirect) và bỏ BCG (không còn dữ liệu ở cả 3 nguồn).
TOP_100 = [
    "ACB", "BCM", "BID", "BVH", "CTG", "FPT", "GAS", "GVR", "HDB", "HPG",
    "MBB", "MSN", "MWG", "PLX", "POW", "SAB", "SHB", "SSB", "SSI", "STB",
    "TCB", "TPB", "VCB", "VHM", "VIB", "VIC", "VJC", "VNM", "VPB", "VRE",
    "AAA", "AGG", "ANV", "ASM", "BMP", "BSI", "BWE", "CII", "CMG",
    "CRE", "CTR", "CTS", "DBC", "DCM", "DGC", "DGW", "DIG", "DPM", "DRC",
    "DXG", "DXS", "EIB", "EVF", "FRT", "FTS", "GEG", "GEX", "GMD", "HAG",
    "HAH", "HCM", "HDC", "HDG", "HHV", "HSG", "HT1", "IDC", "IJC", "KBC",
    "KDC", "KDH", "KOS", "LPB", "MSB", "NAB", "NKG", "NLG", "NT2", "OCB",
    "PAN", "PDR", "PET", "PHR", "PNJ", "PPC", "PTB", "PVD", "PVT", "REE",
    "SAM", "SBT", "SCR", "SCS", "SJS", "SZC", "TCM", "VCI", "VGC", "VND",
]
EXTRA = ["PC1", "TCH"]
WATCH_LIST = TOP_100 + [t for t in EXTRA if t not in TOP_100]

KEEP_SESSIONS = 90
FETCH_CALENDAR_DAYS = 200
COLUMNS = ["trading_date", "open", "high", "low", "close", "volume"]
VN_TZ = timezone(timedelta(hours=7))

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}
RSS_HEADERS = {
    **HEADERS,
    "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
}

RSS_FEEDS = [
    ("CafeF", "https://cafef.vn/thi-truong-chung-khoan.rss"),
    ("VnExpress", "https://vnexpress.net/rss/kinh-doanh.rss"),
    ("Vietstock", "https://vietstock.vn/830/chung-khoan/co-phieu.rss"),
]

# Mã dễ trùng với từ thông dụng trong bài báo (VD: "100 tỷ VND")
AMBIGUOUS_TICKERS = {"VND"}

POSITIVE_WORDS = [
    "tăng mạnh", "bứt phá", "vượt đỉnh", "lãi lớn", "kỷ lục", "tích cực",
    "khởi sắc", "mua ròng", "cổ tức", "mở rộng", "tăng trưởng", "hồi phục",
    "đột biến", "lợi nhuận tăng", "trúng thầu", "nâng hạng", "hưởng lợi",
]
NEGATIVE_WORDS = [
    "giảm sâu", "bán tháo", "thua lỗ", "lỗ ròng", "sụt giảm", "tiêu cực",
    "bán ròng", "cảnh báo", "đình chỉ", "hủy niêm yết", "vi phạm", "nợ xấu",
    "lao dốc", "áp lực bán", "giảm sàn", "thận trọng", "suy giảm",
]

# Theo dõi lỗi liên tiếp để tự ngắt nguồn chết (tránh spam 100+ lỗi 404 giống TCBS)
_provider_dead_streak = {}
_provider_disabled = set()
DEAD_LIMIT = 3


def classify_sentiment(text_str: str) -> str:
    lower = text_str.lower()
    pos = sum(1 for w in POSITIVE_WORDS if w in lower)
    neg = sum(1 for w in NEGATIVE_WORDS if w in lower)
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
    found = set()
    # Trong tiêu đề: bắt mã 3 chữ in hoa (loại trừ VND đứng một mình)
    for code in re.findall(r"\b[A-Z]{3}\b", title):
        if code in ticker_set and code not in AMBIGUOUS_TICKERS:
            found.add(code)

    # Trong mô tả ngắn: chỉ bắt khi đi kèm dấu ngoặc hoặc ngữ cảnh chứng khoán
    combined = f"{title} {desc}"
    for m in re.findall(r"\(([A-Z]{3})\)", combined):
        if m in ticker_set:
            found.add(m)
    for m in re.findall(
        r"(?:HOSE|HNX|UPCOM|mã|cổ phiếu|CP)\s*[:\-]?\s*([A-Z]{3})\b",
        combined,
        flags=re.IGNORECASE,
    ):
        up = m.upper()
        if up in ticker_set:
            found.add(up)

    if "VND" in ticker_set and (
        re.search(r"\(VND\)", combined)
        or re.search(r"\bVNDirect\b", combined, flags=re.IGNORECASE)
        or re.search(r"(?:mã|cổ phiếu|CP)\s*[:\-]?\s*VND\b", combined, flags=re.IGNORECASE)
    ):
        found.add("VND")

    return found


def parse_xml_safe(content: bytes) -> ET.Element:
    text_xml = content.decode("utf-8", errors="replace").lstrip("\ufeff")
    text_xml = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text_xml)
    return ET.fromstring(text_xml.encode("utf-8"))


# --- PARSER DỮ LIỆU GIÁ ---
def parse_tcbs(payload: dict) -> pd.DataFrame:
    rows = payload.get("data") or []
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.DataFrame(rows)
    df["trading_date"] = df["tradingDate"].astype(str).str.slice(0, 10)
    return df[COLUMNS]


def parse_arrays(payload: dict) -> pd.DataFrame:
    data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
    timestamps = data.get("t") or []
    if not timestamps:
        return pd.DataFrame(columns=COLUMNS)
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


# Đưa VNDirect lên đầu (đã kiểm chứng chạy ổn), SSI dự phòng, TCBS cuối cùng kèm circuit-breaker
PROVIDERS = [
    (
        "vndirect",
        "https://dchart-api.vndirect.com.vn/dchart/history",
        lambda t, a, b: {"symbol": t, "resolution": "D", "from": a, "to": b},
        parse_arrays,
    ),
    (
        "ssi",
        "https://iboard-api.ssi.com.vn/statistics/charts/history",
        lambda t, a, b: {"symbol": t, "resolution": "1D", "from": a, "to": b},
        parse_arrays,
    ),
    (
        "tcbs",
        "https://apipubaws.tcbs.com.vn/stock-insight/v1/stock/bars-long-term",
        lambda t, a, b: {
            "ticker": t,
            "type": "stock",
            "resolution": "D",
            "from": a,
            "to": b,
        },
        parse_tcbs,
    ),
]


def fetch_from_provider(name: str, url: str, params: dict, parser) -> pd.DataFrame:
    if name in _provider_disabled:
        return pd.DataFrame()

    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=25)
    except requests.RequestException as exc:
        print(f"  [{name}] Lỗi kết nối: {exc}")
        return pd.DataFrame()

    if resp.status_code != 200:
        snippet = resp.text[:140].replace("\n", " ")
        print(f"  [{name}] HTTP {resp.status_code}: {snippet}")
        if resp.status_code in (404, 410):
            streak = _provider_dead_streak.get(name, 0) + 1
            _provider_dead_streak[name] = streak
            if streak >= DEAD_LIMIT:
                _provider_disabled.add(name)
                print(
                    f"  [{name}] Tự động tạm ngưng nguồn này trong phần còn lại "
                    f"(HTTP {resp.status_code} liên tiếp {streak} lần)."
                )
        return pd.DataFrame()

    _provider_dead_streak[name] = 0
    try:
        df = parser(resp.json())
    except Exception as exc:
        print(f"  [{name}] Lỗi đọc JSON: {exc}")
        return pd.DataFrame()

    if df.empty:
        print(f"  [{name}] HTTP 200 nhưng không có dữ liệu.")
        return pd.DataFrame()
    return df


def get_stock_data(ticker: str, snapshot_date: str) -> pd.DataFrame:
    now_ts = int(time.time())
    start_ts = now_ts - FETCH_CALENDAR_DAYS * 86400

    for name, url, param_fn, parser in PROVIDERS:
        raw_df = fetch_from_provider(
            name, url, param_fn(ticker, start_ts, now_ts), parser
        )
        if raw_df.empty:
            continue

        df = raw_df[COLUMNS].copy()
        for col in COLUMNS[1:]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = (
            df.dropna(subset=["close"])
            .drop_duplicates("trading_date", keep="last")
            .sort_values("trading_date")
            .tail(KEEP_SESSIONS)
            .reset_index(drop=True)
        )
        if df.empty:
            continue

        df["volume"] = df["volume"].round().astype("Int64")
        df["ticker"] = ticker
        df["source"] = name
        df["snapshot_date"] = snapshot_date
        return df

    return pd.DataFrame()


# --- THU THẬP TIN TỨC THỊ TRƯỜNG & MÃ CỔ PHIẾU ---
def fetch_all_news(tickers: list) -> pd.DataFrame:
    news_rows = []
    ticker_set = set(tickers)
    now_str = datetime.now(VN_TZ).strftime("%Y-%m-%d %H:%M")

    # 1. Lấy tin thị trường từ RSS (CafeF, VnExpress, Vietstock)
    print("  -> Đang quét nguồn RSS tin tức...")
    for source_name, feed_url in RSS_FEEDS:
        try:
            resp = requests.get(feed_url, headers=RSS_HEADERS, timeout=20)
            if resp.status_code != 200:
                print(
                    f"  [RSS {source_name}] LỖI HTTP {resp.status_code} "
                    f"({feed_url}) — {resp.text[:100].replace(chr(10), ' ')}"
                )
                continue

            root = parse_xml_safe(resp.content)
            items = root.findall(".//item")
            is_atom = False
            if not items:
                items = root.findall(".//{http://www.w3.org/2005/Atom}entry")
                is_atom = bool(items)

            market_cnt = 0
            ticker_cnt = 0
            for item in items[:30]:
                if is_atom:
                    ns = "{http://www.w3.org/2005/Atom}"
                    title = clean_html(item.findtext(f"{ns}title", ""))
                    link_el = item.find(f"{ns}link")
                    link = (link_el.get("href", "") if link_el is not None else "").strip()
                    desc = clean_html(
                        item.findtext(f"{ns}summary", "")
                        or item.findtext(f"{ns}content", "")
                    )[:280]
                    pub_raw = item.findtext(f"{ns}updated", "") or item.findtext(
                        f"{ns}published", ""
                    )
                    pub_str = pub_raw[:16].replace("T", " ") if pub_raw else now_str
                else:
                    title = clean_html(item.findtext("title", ""))
                    link = (item.findtext("link", "") or "").strip()
                    desc = clean_html(item.findtext("description", ""))[:280]
                    pub_raw = item.findtext("pubDate", "")
                    try:
                        dt = parsedate_to_datetime(pub_raw).astimezone(VN_TZ)
                        pub_str = dt.strftime("%Y-%m-%d %H:%M")
                    except Exception:
                        pub_str = now_str

                if not title or not link:
                    continue

                sentiment = classify_sentiment(f"{title} {desc}")
                news_rows.append(
                    {
                        "ticker": "MARKET",
                        "title": title,
                        "summary": desc,
                        "url": link,
                        "source": source_name,
                        "published_at": pub_str,
                        "sentiment": sentiment,
                    }
                )
                market_cnt += 1

                for code in extract_tickers(title, desc, ticker_set):
                    news_rows.append(
                        {
                            "ticker": code,
                            "title": title,
                            "summary": desc,
                            "url": link,
                            "source": source_name,
                            "published_at": pub_str,
                            "sentiment": sentiment,
                        }
                    )
                    ticker_cnt += 1

            print(
                f"  [RSS {source_name}] HTTP 200 — lấy được {market_cnt} tin thị trường, "
                f"gắn {ticker_cnt} lượt tin theo mã."
            )
        except Exception as exc:
            print(f"  [RSS {source_name}] Lỗi tải/đọc XML: {exc}")

    # 2. Lấy tin doanh nghiệp từng mã từ TCBS API (có circuit-breaker nếu TCBS trả 404/403)
    print("  -> Đang thử lấy tin riêng doanh nghiệp từ TCBS API...")
    tcbs_news_cnt = 0
    tcbs_fail_streak = 0
    for ticker in tickers:
        if tcbs_fail_streak >= DEAD_LIMIT:
            print(
                f"  [TCBS News] Tạm ngưng sau {tcbs_fail_streak} lỗi liên tiếp "
                "(dùng nguồn RSS làm chính)."
            )
            break
        try:
            url = f"https://apipubaws.tcbs.com.vn/tcanalysis/v1/ticker/{ticker}/activity-news"
            resp = requests.get(
                url, params={"page": 0, "size": 4}, headers=HEADERS, timeout=12
            )
            if resp.status_code != 200:
                tcbs_fail_streak += 1
                print(
                    f"  [TCBS News {ticker}] HTTP {resp.status_code}: "
                    f"{resp.text[:100].replace(chr(10), ' ')}"
                )
                continue

            tcbs_fail_streak = 0
            items = resp.json().get("listActivityNews") or []
            for it in items:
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
                summary = clean_html(it.get("shortContent", ""))[:280]
                news_rows.append(
                    {
                        "ticker": ticker,
                        "title": title,
                        "summary": summary,
                        "url": link,
                        "source": "TCBS",
                        "published_at": pub_raw or now_str,
                        "sentiment": classify_sentiment(f"{title} {summary}"),
                    }
                )
                tcbs_news_cnt += 1
        except Exception as exc:
            tcbs_fail_streak += 1
            print(f"  [TCBS News {ticker}] Lỗi: {exc}")
        time.sleep(0.1)

    print(f"  [TCBS News] Thu được {tcbs_news_cnt} tin doanh nghiệp.")

    if not news_rows:
        print("  CẢNH BÁO: Không thu thập được bất kỳ bản tin nào ở lần chạy này.")
        return pd.DataFrame()

    news_df = pd.DataFrame(news_rows)
    news_df = (
        news_df.drop_duplicates(subset=["ticker", "title"], keep="first")
        .sort_values("published_at", ascending=False)
        .reset_index(drop=True)
    )
    mkt_total = int((news_df["ticker"] == "MARKET").sum())
    tk_total = int((news_df["ticker"] != "MARKET").sum())
    print(
        f"  Tổng kết tin tức: {mkt_total} tin thị trường, "
        f"{tk_total} tin theo mã (tổng {len(news_df)} dòng)."
    )
    return news_df


# --- KẾT NỐI & NẠP NEON ---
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


def describe_connection(engine):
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
                f"Có quyền CREATE schema public: {row[2]}"
            )
    except Exception as exc:
        print(f"Không kiểm tra được thông tin kết nối Neon: {exc}")


def load_to_database(engine, combined_df: pd.DataFrame, news_df: pd.DataFrame):
    create_prices_sql = """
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
    """
    create_news_sql = """
    CREATE TABLE IF NOT EXISTS market_news (
        ticker       TEXT NOT NULL,
        title        TEXT NOT NULL,
        summary      TEXT,
        url          TEXT,
        source       TEXT,
        published_at TEXT,
        sentiment    TEXT,
        PRIMARY KEY (ticker, title)
    )
    """
    watch_set = set(WATCH_LIST)
    with engine.begin() as conn:
        conn.execute(text(create_prices_sql))
        conn.execute(text(create_news_sql))

        fetched_tickers = combined_df["ticker"].unique().tolist()
        for ticker in fetched_tickers:
            conn.execute(
                text("DELETE FROM daily_prices WHERE ticker = :t"), {"t": ticker}
            )

        combined_df.to_sql(
            "daily_prices",
            conn,
            if_exists="append",
            index=False,
            method="multi",
            chunksize=500,
        )

        # Dọn mã đã bỏ khỏi WATCH_LIST (khi lấy được phần lớn danh sách)
        if len(fetched_tickers) >= len(WATCH_LIST) * 0.5:
            existing = [
                r[0]
                for r in conn.execute(
                    text("SELECT DISTINCT ticker FROM daily_prices")
                ).fetchall()
            ]
            for old_t in existing:
                if old_t not in watch_set:
                    conn.execute(
                        text("DELETE FROM daily_prices WHERE ticker = :t"), {"t": old_t}
                    )

        # Dọn dẹp phiên cũ hơn phiên thứ 90
        for ticker in fetched_tickers:
            cutoff = conn.execute(
                text(
                    "SELECT DISTINCT trading_date FROM daily_prices "
                    "WHERE ticker = :t ORDER BY trading_date DESC LIMIT 1 OFFSET 89"
                ),
                {"t": ticker},
            ).scalar()
            if cutoff is not None:
                conn.execute(
                    text(
                        "DELETE FROM daily_prices "
                        "WHERE ticker = :t AND trading_date < :cutoff"
                    ),
                    {"t": ticker, "cutoff": cutoff},
                )

        if not news_df.empty:
            conn.execute(text("DELETE FROM market_news"))
            news_df.to_sql(
                "market_news",
                conn,
                if_exists="append",
                index=False,
                method="multi",
                chunksize=500,
            )
            news_note = f"{len(news_df)} bản tin mới vào market_news"
        else:
            news_note = "0 bản tin mới (giữ nguyên dữ liệu cũ trong market_news nếu có)"

    print(
        f"Đã lưu xong {len(fetched_tickers)} mã vào daily_prices và {news_note}."
    )


def main():
    engine = make_engine()
    describe_connection(engine)
    snapshot_date = datetime.now(VN_TZ).strftime("%Y-%m-%d")
    print(f"=== [{VERSION}] BẮT ĐẦU ĐỒNG BỘ {len(WATCH_LIST)} MÃ & TIN TỨC ({snapshot_date}) ===")

    frames = []
    failed = []

    for idx, ticker in enumerate(WATCH_LIST, start=1):
        df = get_stock_data(ticker, snapshot_date)
        if df.empty:
            failed.append(ticker)
            print(f"[{idx}/{len(WATCH_LIST)}] {ticker}: THẤT BẠI các nguồn khả dụng.")
        else:
            frames.append(df)
            src = df["source"].iloc[0]
            if idx <= 5 or idx % 20 == 0 or idx == len(WATCH_LIST):
                print(
                    f"[{idx}/{len(WATCH_LIST)}] {ticker}: OK ({len(df)} phiên từ {src}) "
                    f"| Thành công: {len(frames)}, Bỏ qua: {len(failed)}"
                )
        time.sleep(0.35)

    if not frames:
        print("LỖI NGHIÊM TRỌNG: Không lấy được dữ liệu của bất kỳ mã nào.")
        sys.exit(1)

    print("Đang thu thập tin tức thị trường & doanh nghiệp...")
    combined_df = pd.concat(frames, ignore_index=True)
    ok_tickers = combined_df["ticker"].unique().tolist()
    news_df = fetch_all_news(ok_tickers)

    load_to_database(engine, combined_df, news_df)

    if failed:
        print(
            f"Lưu ý: {len(failed)} mã không có dữ liệu giao dịch mới: {', '.join(failed)}"
        )
    if len(failed) > len(WATCH_LIST) * 0.15:
        sys.exit(1)

    print(f"=== [{VERSION}] Hoàn tất Trạm 1 thành công! ===")


if __name__ == "__main__":
    main()
