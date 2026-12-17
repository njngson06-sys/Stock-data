# QuantPulse VN — Quant Data Pipeline V4.0

Hệ thống thu thập, chấm điểm kỹ thuật + cơ bản + dòng tiền tổ chức toàn thị trường Việt Nam (`HOSE`, `HNX`, `UPCoM`), lưu trữ trên Neon PostgreSQL, xuất Dashboard web dạng shard lazy-load lên GitHub Pages, ghi chú Obsidian Dataview và cảnh báo Telegram.

## Cấu trúc gói V4.0

- `config.py`: Cấu hình phạm vi (`MARKET_SCOPE`), ngưỡng chỉ báo, phân ngành chuẩn hóa, hàm `get_database_url()` (ưu tiên `NEON_DATABASE_URL`, dự phòng `DATABASE_URL`).
- `scraper.py`: Trạm 1 — Đồng bộ danh mục toàn thị trường, 4 chỉ số (`VNINDEX`, `VN30`, `HNXINDEX`, `UPCOMINDEX`), OHLCV tăng dần, BCTC/cơ bản, dòng tiền khối ngoại/tự doanh và tin tức RSS/TCBS vào 6 bảng Neon.
- `indicators.py`: Trạm 2 — Tính chỉ báo vector hóa (RSI, MFI, CMF, ATR, ADX, MACD, Bollinger), chấm `quant_score`, `fundamental_score`, `inst_flow_score`, `composite_score` / `composite_badge`, mẫu hình, tổng hợp thị trường và backtest.
- `charts.py`: Trạm 3 — Xuất `site/index.html` (nhúng 30 mã đầu + shard JSON `site/data/s/*.json`), `site/signals.csv`, `site/daily_report.md`, `obsidian_vault/daily/*.md`, `obsidian_vault/tickers/*.md` (giữ nguyên vùng `USER_NOTES_START`/`USER_NOTES_END`).
- `notify.py`: Trạm 4 — Gửi cảnh báo HTML Telegram (tùy chọn).
- `scripts/fetch_and_push.py`: CLI điều phối hợp nhất cả 4 trạm (`--scope`, `--full-sync`, `--skip-*`).
- `test_pipeline.py`: Bộ unit test offline xác minh cả 4 module + XSS + Obsidian + Telegram.
- `.github/workflows/main.yml`: GitHub Actions chạy tự động 17:15 giờ VN (Thứ 2 – Thứ 6), `timeout-minutes: 90`, truyền đồng thời `NEON_DATABASE_URL` và `DATABASE_URL`.
- `sql/neon_schema_and_queries.sql`: Schema 9 bảng và truy vấn kiểm tra trên Neon SQL Editor.
- `obsidian/QuantPulse_Dashboard.md`: Mẫu bảng điều khiển Dataview.

## Cách nâng cấp từ V2.1 / V3.0 lên V4.0 trên GitHub

1. Giải nén `quant-data-pipeline-v4.0.zip` và **ghi đè toàn bộ** các file ở thư mục gốc repo (`config.py`, `scraper.py`, `indicators.py`, `charts.py`, `notify.py`, `test_pipeline.py`, `requirements.txt`, `scripts/`, `sql/`, `obsidian/`, `.github/workflows/main.yml`).
2. Vào **Settings → Secrets and variables → Actions** kiểm tra đã có Secret `NEON_DATABASE_URL` (hoặc `DATABASE_URL`). Tùy chọn thêm `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`.
3. Xóa các file workflow cũ bị trùng (nếu có `daily_run.yml` hay `update_stocks.yml`) trong `.github/workflows/`, chỉ giữ lại `main.yml`.
4. Vào tab **Actions → Daily Stock Scraper V4.0 → Run workflow** (lần đầu nên thử `TOP100` để kiểm tra luồng nhanh < 60s, sau đó chạy `ALL`).
