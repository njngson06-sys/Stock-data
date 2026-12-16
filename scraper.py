import os
import sys
import time
from datetime import datetime, timedelta, timezone
import pandas as pd
import requests
from sqlalchemy import create_engine, text

# --- CẤU HÌNH ---
TOP_100 = [
    "ACB", "BCM", "BID", "BVH", "CTG", "FPT", "GAS", "GVR", "HDB", "HPG",
    "MBB", "MSN", "MWG", "PLX", "POW", "SAB", "SHB", "SSB", "SSI", "STB",
    "TCB", "TPB", "VCB", "VHM", "VIB", "VIC", "VJC", "VNM", "VPB", "VRE",
    "AAA", "AGG", "ANV", "ASM", "BCG", "BMP", "BSI", "BWE", "CII", "CMG",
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
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}
VN_TZ = timezone(timedelta(hours=7))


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


PROVIDERS = [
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
]


def fetch_from_provider(name: str, url: str, params: dict, parser) -> pd.DataFrame:
    try:
        resp = requests.get(url, params=params, headers=HEADERS, timeout=30)
    except requests.RequestException as exc:
        print(f"  [{name}] Lỗi kết nối mạng: {exc}")
        return pd.DataFrame()

    if resp.status_code != 200:
        snippet = resp.text[:150].replace("\n", " ")
        print(f"  [{name}] HTTP {resp.status_code}: {snippet}")
        return pd.DataFrame()

    try:
        payload = resp.json()
        df = parser(payload)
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
    with engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT current_user, current_database(), "
                "has_schema_privilege('public', 'CREATE')"
            )
        ).fetchone()
        print(
            f"Kết nối Neon: role={row[0]} | db={row[1]} | "
            f"Có quyền CREATE schema public: {row[2]}"
        )


def load_to_database(engine, combined_df: pd.DataFrame):
    create_sql = """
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
    with engine.begin() as conn:
        conn.execute(text(create_sql))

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

        existing = [
            r[0]
            for r in conn.execute(
                text("SELECT DISTINCT ticker FROM daily_prices")
            ).fetchall()
        ]
        for ticker in existing:
            if ticker not in WATCH_LIST:
                conn.execute(
                    text("DELETE FROM daily_prices WHERE ticker = :t"), {"t": ticker}
                )
                continue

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

        summary = conn.execute(
            text(
                "SELECT ticker, COUNT(*) AS n, MIN(trading_date), MAX(trading_date), "
                "MAX(source) FROM daily_prices GROUP BY ticker ORDER BY ticker"
            )
        ).fetchall()
        print(f"\nTổng kết bảng daily_prices ({len(summary)} mã):")
        for r in summary[:10]:
            print(f"  {r[0]}: {r[1]} phiên ({r[2]} -> {r[3]}) [{r[4]}]")
        if len(summary) > 10:
            print(f"  ... và {len(summary) - 10} mã khác.")


def main():
    engine = make_engine()
    describe_connection(engine)
    snapshot_date = datetime.now(VN_TZ).strftime("%Y-%m-%d")
    print(f"Bắt đầu lấy dữ liệu {len(WATCH_LIST)} mã (snapshot={snapshot_date})...")

    frames = []
    failed = []

    for idx, ticker in enumerate(WATCH_LIST, start=1):
        df = get_stock_data(ticker, snapshot_date)
        if df.empty:
            failed.append(ticker)
            print(f"[{idx}/{len(WATCH_LIST)}] {ticker}: THẤT BẠI cả 3 nguồn.")
        else:
            frames.append(df)
            src = df["source"].iloc[0]
            print(f"[{idx}/{len(WATCH_LIST)}] {ticker}: OK ({len(df)} phiên từ {src}).")
        time.sleep(1)

    if not frames:
        print("LỖI NGHIÊM TRỌNG: Không lấy được dữ liệu của bất kỳ mã nào.")
        sys.exit(1)

    combined_df = pd.concat(frames, ignore_index=True)
    load_to_database(engine, combined_df)

    if failed:
        print(f"\nCẢNH BÁO: {len(failed)} mã lỗi: {', '.join(failed)}")
        sys.exit(1)

    print("\nHoàn tất Trạm 1 (scraper.py) thành công 100%!")


if __name__ == "__main__":
    main()
