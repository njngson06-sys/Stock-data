import argparse
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


def parse_args():
    parser = argparse.ArgumentParser(
        description="QuantPulse VN V4.0 — Điều phối trọn bộ 4 trạm dữ liệu -> Neon -> Dashboard/Obsidian -> Telegram."
    )
    parser.add_argument(
        "--scope",
        choices=["ALL", "TOP100"],
        default=None,
        help="Phạm vi lấy mã: ALL (toàn thị trường HOSE+HNX+UPCoM) hoặc TOP100.",
    )
    parser.add_argument(
        "--full-sync",
        action="store_true",
        help="Ép đồng bộ lại toàn bộ lịch sử giá (bỏ qua chế độ incremental).",
    )
    parser.add_argument("--skip-fundamentals", action="store_true", help="Bỏ qua dữ liệu BCTC/cơ bản.")
    parser.add_argument("--skip-flow", action="store_true", help="Bỏ qua dòng tiền khối ngoại/tự doanh.")
    parser.add_argument("--skip-news", action="store_true", help="Bỏ qua tin tức RSS/TCBS.")
    parser.add_argument("--skip-indicators", action="store_true", help="Bỏ qua Trạm 2 (indicators.py).")
    parser.add_argument("--skip-charts", action="store_true", help="Bỏ qua Trạm 3 (charts.py).")
    parser.add_argument("--skip-notify", action="store_true", help="Bỏ qua Trạm 4 (notify.py).")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.scope:
        os.environ["MARKET_SCOPE"] = args.scope
    if args.full_sync:
        os.environ["FORCE_FULL_SYNC"] = "1"

    import config
    import scraper

    print(f"=== [{config.VERSION}] CHẠY HỢP NHẤT PIPELINE (scope={config.MARKET_SCOPE}) ===")
    scraper.main(
        scope=config.MARKET_SCOPE,
        skip_fundamentals=args.skip_fundamentals,
        skip_flow=args.skip_flow,
        skip_news=args.skip_news,
    )

    if not args.skip_indicators:
        import indicators
        indicators.main()

    if not args.skip_charts:
        import charts
        charts.main()

    if not args.skip_notify:
        import notify
        notify.main()

    print(f"=== [{config.VERSION}] HOÀN TẤT TOÀN BỘ PIPELINE ===")


if __name__ == "__main__":
    main()
