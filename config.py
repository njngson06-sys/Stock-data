import os
import sys
from datetime import timedelta, timezone

VERSION = "V4.0"
APP_NAME = "QuantPulse VN"
VN_TZ = timezone(timedelta(hours=7))


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


# --- PHẠM VI THỊ TRƯỜNG ---
# "ALL": tự động lấy toàn thị trường HOSE + HNX + UPCOM (~1.500-1.700 mã)
# "TOP100": chỉ lấy 101 mã thanh khoản lớn (chạy nhanh < 60 giây)
MARKET_SCOPE = os.environ.get("MARKET_SCOPE", "ALL").strip().upper()
if MARKET_SCOPE not in ("ALL", "TOP100"):
    MARKET_SCOPE = "ALL"

# Ngưỡng GTGD TB 20 phiên tối thiểu (tỷ VND) nếu muốn lọc ngay khi tính (0 = giữ tất cả)
MIN_AVG_VAL_BILLION = _env_float("MIN_AVG_VAL_BILLION", 0.0)

# --- DANH SÁCH 101 MÃ DỰ PHÒNG / CHẾ ĐỘ TOP100 ---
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

# Chỉ số tham chiếu cả 3 sàn (bảng market_benchmarks)
BENCHMARKS = ["VNINDEX", "VN30", "HNXINDEX", "UPCOMINDEX"]

# Phân ngành chuẩn hóa cho 101 mã lõi (ưu tiên hơn nhãn ngành thô từ API)
SECTOR_MAP = {
    # Ngân hàng (18)
    "ACB": "Ngân hàng", "BID": "Ngân hàng", "CTG": "Ngân hàng", "EIB": "Ngân hàng",
    "HDB": "Ngân hàng", "LPB": "Ngân hàng", "MBB": "Ngân hàng", "MSB": "Ngân hàng",
    "NAB": "Ngân hàng", "OCB": "Ngân hàng", "SHB": "Ngân hàng", "SSB": "Ngân hàng",
    "STB": "Ngân hàng", "TCB": "Ngân hàng", "TPB": "Ngân hàng", "VCB": "Ngân hàng",
    "VIB": "Ngân hàng", "VPB": "Ngân hàng",
    # Chứng khoán (7)
    "BSI": "Chứng khoán", "CTS": "Chứng khoán", "FTS": "Chứng khoán", "HCM": "Chứng khoán",
    "SSI": "Chứng khoán", "VCI": "Chứng khoán", "VND": "Chứng khoán",
    # Bảo hiểm & Tài chính khác (2)
    "BVH": "Bảo hiểm & Tài chính", "EVF": "Bảo hiểm & Tài chính",
    # Bất động sản (18)
    "AGG": "Bất động sản", "CRE": "Bất động sản", "DIG": "Bất động sản", "DXG": "Bất động sản",
    "DXS": "Bất động sản", "HDC": "Bất động sản", "HDG": "Bất động sản", "IJC": "Bất động sản",
    "KDH": "Bất động sản", "KOS": "Bất động sản", "NLG": "Bất động sản", "PDR": "Bất động sản",
    "SCR": "Bất động sản", "SJS": "Bất động sản", "TCH": "Bất động sản", "VHM": "Bất động sản",
    "VIC": "Bất động sản", "VRE": "Bất động sản",
    # KCN & Cao su (7)
    "BCM": "KCN & Cao su", "GVR": "KCN & Cao su", "IDC": "KCN & Cao su", "KBC": "KCN & Cao su",
    "PHR": "KCN & Cao su", "SZC": "KCN & Cao su", "VGC": "KCN & Cao su",
    # Thép & Kim loại (3)
    "HPG": "Thép & Kim loại", "HSG": "Thép & Kim loại", "NKG": "Thép & Kim loại",
    # Dầu khí (4)
    "GAS": "Dầu khí", "PLX": "Dầu khí", "PVD": "Dầu khí", "PVT": "Dầu khí",
    # Điện & Tiện ích (7)
    "BWE": "Điện & Tiện ích", "GEG": "Điện & Tiện ích", "NT2": "Điện & Tiện ích",
    "PC1": "Điện & Tiện ích", "POW": "Điện & Tiện ích", "PPC": "Điện & Tiện ích",
    "REE": "Điện & Tiện ích",
    # Công nghệ & Viễn thông (4)
    "CMG": "Công nghệ & VT", "CTR": "Công nghệ & VT", "FPT": "Công nghệ & VT",
    "SAM": "Công nghệ & VT",
    # Bán lẻ & Phân phối (5)
    "DGW": "Bán lẻ", "FRT": "Bán lẻ", "MWG": "Bán lẻ", "PET": "Bán lẻ", "PNJ": "Bán lẻ",
    # Thực phẩm, Đồ uống & Nông nghiệp (8)
    "DBC": "Thực phẩm & Nông nghiệp", "HAG": "Thực phẩm & Nông nghiệp",
    "KDC": "Thực phẩm & Nông nghiệp", "MSN": "Thực phẩm & Nông nghiệp",
    "PAN": "Thực phẩm & Nông nghiệp", "SAB": "Thực phẩm & Nông nghiệp",
    "SBT": "Thực phẩm & Nông nghiệp", "VNM": "Thực phẩm & Nông nghiệp",
    # Thủy sản & Dệt may (3)
    "ANV": "Thủy sản & Dệt may", "ASM": "Thủy sản & Dệt may", "TCM": "Thủy sản & Dệt may",
    # Hóa chất, Phân bón & VLXD (8)
    "AAA": "Hóa chất & VLXD", "BMP": "Hóa chất & VLXD", "DCM": "Hóa chất & VLXD",
    "DGC": "Hóa chất & VLXD", "DPM": "Hóa chất & VLXD", "DRC": "Hóa chất & VLXD",
    "HT1": "Hóa chất & VLXD", "PTB": "Hóa chất & VLXD",
    # Xây dựng & Hạ tầng (3)
    "CII": "Xây dựng & Hạ tầng", "GEX": "Xây dựng & Hạ tầng", "HHV": "Xây dựng & Hạ tầng",
    # Cảng biển & Vận tải (4)
    "GMD": "Cảng & Vận tải", "HAH": "Cảng & Vận tải", "SCS": "Cảng & Vận tải",
    "VJC": "Cảng & Vận tải",
}

_SECTOR_RULES = [
    (("ngân hàng", "bank"), "Ngân hàng"),
    (("chứng khoán", "môi giới", "securities", "brokerage"), "Chứng khoán"),
    (("bảo hiểm", "tài chính", "insurance", "financial"), "Bảo hiểm & Tài chính"),
    (("khu công nghiệp", "cao su", "industrial park", "rubber"), "KCN & Cao su"),
    (("bất động sản", "real estate", "nhà ở"), "Bất động sản"),
    (("thép", "kim loại", "steel", "metal", "khoáng sản", "mining"), "Thép & Kim loại"),
    (("dầu khí", "năng lượng", "oil", "gas", "petrol"), "Dầu khí"),
    (("điện", "nước", "tiện ích", "electricity", "water", "utility"), "Điện & Tiện ích"),
    (("công nghệ", "viễn thông", "phần mềm", "telecom", "technology", "it "), "Công nghệ & VT"),
    (("bán lẻ", "phân phối", "retail", "commerce"), "Bán lẻ"),
    (("dược", "y tế", "pharma", "health"), "Dược & Y tế"),
    (("thủy sản", "dệt may", "may mặc", "seafood", "textile", "apparel"), "Thủy sản & Dệt may"),
    (("thực phẩm", "đồ uống", "nông nghiệp", "đường", "sữa", "food", "beverage", "agri"), "Thực phẩm & Nông nghiệp"),
    (("hóa chất", "phân bón", "nhựa", "xi măng", "vật liệu", "chemical", "fertilizer", "plastic", "cement"), "Hóa chất & VLXD"),
    (("xây dựng", "hạ tầng", "construction", "infrastructure"), "Xây dựng & Hạ tầng"),
    (("cảng", "vận tải", "logistics", "hàng không", "port", "shipping", "transport", "aviation"), "Cảng & Vận tải"),
    (("du lịch", "giải trí", "khách sạn", "travel", "hotel"), "Du lịch & Giải trí"),
    (("giáo dục", "truyền thông", "education", "media"), "Giáo dục & Truyền thông"),
]

# --- CẤU HÌNH THU THẬP & TỐI ƯU BỘ NHỚ / NEON ---
KEEP_SESSIONS = _env_int("KEEP_SESSIONS", 250)  # ~1 năm giao dịch trong daily_prices
# Tính indicators trên đủ 250 phiên trong RAM, sau đó giữ số phiên tối ưu trong Neon Free Tier (0.5 GB)
INDICATORS_KEEP_SESSIONS = _env_int(
    "INDICATORS_KEEP_SESSIONS", 180 if MARKET_SCOPE == "ALL" else 250
)
CHART_SESSIONS = _env_int("CHART_SESSIONS", 180)
FETCH_CALENDAR_DAYS = 400
INCREMENTAL_CALENDAR_DAYS = 35  # Đồng bộ tăng dần ngày thường (rất nhanh cho 1.600+ mã)
FORCE_FULL_SYNC = os.environ.get("FORCE_FULL_SYNC", "0").strip().lower() in (
    "1", "true", "yes",
)

NEWS_RETENTION_DAYS = 14
FLOW_HISTORY_DAYS = 45          # ~30 phiên giao dịch để tính lũy kế ngoại/tự doanh 5P & 20P
MAX_WORKERS = _env_int("MAX_WORKERS", 8 if MARKET_SCOPE == "ALL" else 5)
DB_BATCH_SIZE = 2000
TCBS_NEWS_TOP_N = 101           # Chỉ gọi API tin lẻ TCBS tối đa 101 mã lõi để tránh quá tải
INLINE_CHART_LIMIT = _env_int("INLINE_CHART_LIMIT", 30)  # Số mã nhúng sẵn biểu đồ trong index.html

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
}
RSS_HEADERS = {
    **HEADERS,
    "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
}

RSS_FEEDS = [
    ("CafeF", "https://cafef.vn/thi-truong-chung-khoan.rss"),
    ("CafeF DN", "https://cafef.vn/doanh-nghiep.rss"),
    ("VnExpress", "https://vnexpress.net/rss/kinh-doanh.rss"),
    ("Vietstock", "https://vietstock.vn/830/chung-khoan/co-phieu.rss"),
    ("Vietstock TT", "https://vietstock.vn/144/chung-khoan/thi-truong.rss"),
]

# --- NGƯỠNG CHỈ BÁO KỸ THUẬT ---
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

BB_PERIOD = 20
BB_STD = 2.0

ATR_PERIOD = 14

# --- OBSIDIAN & TELEGRAM ---
OBSIDIAN_TOP_N = 20
OBSIDIAN_TICKER_LIMIT = _env_int("OBSIDIAN_TICKER_LIMIT", 200)  # 0 = xuất tất cả mã
TELEGRAM_MAX_LEN = 3900


def get_sector(ticker: str, raw_sector: str = "") -> str:
    if ticker in SECTOR_MAP:
        return SECTOR_MAP[ticker]
    return normalize_sector(raw_sector)


def normalize_sector(raw_sector: str) -> str:
    txt = (raw_sector or "").strip()
    if not txt:
        return "Khác"
    low = txt.lower()
    for keywords, label in _SECTOR_RULES:
        if any(k in low for k in keywords):
            return label
    return txt[:32] if len(txt) <= 32 else "Khác"


def get_database_url() -> str:
    raw_url = (
        os.environ.get("NEON_DATABASE_URL")
        or os.environ.get("DATABASE_URL")
        or ""
    ).strip().strip("'\"")
    if raw_url.startswith("postgres://"):
        raw_url = "postgresql://" + raw_url[len("postgres://"):]
    return raw_url


def make_engine():
    from sqlalchemy import create_engine

    raw_url = get_database_url()
    if not raw_url:
        print(
            "LỖI: Chưa cấu hình biến môi trường NEON_DATABASE_URL (hoặc DATABASE_URL)."
        )
        sys.exit(1)
    return create_engine(
        raw_url,
        connect_args={"connect_timeout": 30},
        pool_pre_ping=True,
        pool_size=3,
        max_overflow=2,
    )
