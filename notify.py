import html
import os
import time
import pandas as pd
import requests

from config import TELEGRAM_MAX_LEN, VERSION, make_engine


def _safe(val, default="—") -> str:
    if val is None or pd.isna(val):
        return default
    return html.escape(str(val))


def _fmt_num(val, fmt="{:+.1f}", suffix="", default="—") -> str:
    if val is None or pd.isna(val):
        return default
    try:
        return f"{fmt.format(float(val))}{suffix}"
    except (TypeError, ValueError):
        return default


def build_telegram_message(
    latest_df: pd.DataFrame,
    summary_row: dict,
    news_df: pd.DataFrame,
    dashboard_url: str = "",
) -> str:
    date_str = _safe(summary_row.get("trading_date"), "")[:10]
    vni = summary_row.get("vni_close")
    vni_p1 = summary_row.get("vni_pct_1d")
    b20 = summary_row.get("breadth_ma20_pct")
    regime = _safe(summary_row.get("regime_label"), "N/A")

    vni_line = (
        f"<b>{float(vni):.2f}</b> ({float(vni_p1):+.2f}%)"
        if vni is not None and pd.notna(vni) and vni_p1 is not None and pd.notna(vni_p1)
        else "Chưa có"
    )
    b20_line = f"{float(b20):.1f}%" if b20 is not None and pd.notna(b20) else "—"

    total_tk = int(summary_row.get("total_tickers") or len(latest_df))
    hose_c = int(summary_row.get("hose_count") or 0)
    hnx_c = int(summary_row.get("hnx_count") or 0)
    upcom_c = int(summary_row.get("upcom_count") or 0)
    bull = int(summary_row.get("bull_count") or 0)
    bear = int(summary_row.get("bear_count") or 0)
    brko_cnt = int(summary_row.get("breakout_count") or 0)

    f_tot = _fmt_num(summary_row.get("foreign_net_total_bn"), "{:+.1f}", " tỷ")
    p_tot = _fmt_num(summary_row.get("prop_net_total_bn"), "{:+.1f}", " tỷ")

    lines = [
        f"📊 <b>QuantPulse VN {VERSION} — {date_str}</b>",
        f"VN-INDEX: {vni_line} | Chế độ: <b>{regime}</b>",
        f"Toàn TT: <b>{total_tk}</b> mã (HOSE {hose_c} · HNX {hnx_c} · UPCoM {upcom_c})",
        f"Độ rộng &gt;MA20: <b>{b20_line}</b> | Tích cực/Tiêu cực: {bull}/{bear} | Breakout: {brko_cnt}",
        f"Ngoại ròng: <b>{f_tot}</b> | Tự doanh ròng: <b>{p_tot}</b>",
        "",
    ]

    score_col = "composite_score" if "composite_score" in latest_df.columns else "quant_score"
    work = latest_df.copy()
    sort_cols = [score_col]
    asc = [False]
    if "foreign_net_5d_bn" in work.columns:
        sort_cols.append("foreign_net_5d_bn")
        asc.append(False)
    if "cmf_20" in work.columns:
        sort_cols.append("cmf_20")
        asc.append(False)

    title_score = "Composite" if score_col == "composite_score" else "Quant"
    lines.append(f"<b>🏆 Top 5 Cổ phiếu Điểm {title_score} cao nhất</b>")
    top5 = work.sort_values(sort_cols, ascending=asc, na_position="last").head(5)
    for _, r in top5.iterrows():
        sc_val = r.get(score_col)
        sc_s = f"{int(sc_val)}đ" if sc_val is not None and pd.notna(sc_val) else "—"
        ex = f" [{_safe(r.get('exchange'))}]" if r.get("exchange") and pd.notna(r.get("exchange")) else ""
        rs_s = _fmt_num(r.get("rs_20d"), "{:+.1f}", "%")
        fn5_s = _fmt_num(r.get("foreign_net_5d_bn"), "{:+.1f}", "tỷ")
        cmf_s = _fmt_num(r.get("cmf_20"), "{:+.2f}")
        extra_metric = f"Ngoại5P {fn5_s}" if "foreign_net_5d_bn" in work.columns and pd.notna(r.get("foreign_net_5d_bn")) else f"CMF {cmf_s}"
        pats = _safe(r.get("patterns"), "")
        pat_txt = f" · <i>{pats}</i>" if pats and pats != "—" else ""
        lines.append(
            f"• <b>{_safe(r['ticker'])}</b>{ex}: <b>{sc_s}</b> "
            f"(RS {rs_s} | {extra_metric}){pat_txt}"
        )

    if "patterns" in work.columns:
        breakouts = work[work["patterns"].fillna("").str.contains("Breakout KL")].sort_values(
            score_col, ascending=False, na_position="last"
        ).head(5)
        if not breakouts.empty:
            lines += ["", "<b>🚀 Breakout KL lớn</b>"]
            lines.append(
                ", ".join(
                    f"<b>{_safe(r['ticker'])}</b> ({int(r[score_col])}đ)"
                    for _, r in breakouts.iterrows()
                    if pd.notna(r.get(score_col))
                )
            )

    if "foreign_net_5d_bn" in work.columns:
        f_top = work[work["foreign_net_5d_bn"].notna() & (work["foreign_net_5d_bn"] > 0)].sort_values(
            "foreign_net_5d_bn", ascending=False
        ).head(5)
        if not f_top.empty:
            lines += ["", "<b>💰 Ngoại gom ròng 5P mạnh nhất</b>"]
            lines.append(
                ", ".join(
                    f"<b>{_safe(r['ticker'])}</b> ({float(r['foreign_net_5d_bn']):+.1f} tỷ)"
                    for _, r in f_top.iterrows()
                )
            )

    if "rsi_14" in work.columns:
        oversold = work[work["rsi_14"].notna() & (work["rsi_14"] <= 30)].sort_values(
            "rsi_14", ascending=True
        ).head(5)
        if not oversold.empty:
            lines += ["", "<b>⚠️ Quá bán RSI (≤30)</b>"]
            lines.append(
                ", ".join(
                    f"<b>{_safe(r['ticker'])}</b> ({float(r['rsi_14']):.1f})"
                    for _, r in oversold.iterrows()
                )
            )

    if news_df is not None and not news_df.empty:
        lines += ["", "<b>📰 Tin thị trường nổi bật</b>"]
        for _, n in news_df.head(3).iterrows():
            title = _safe(n.get("title"), "")
            src = _safe(n.get("source"), "")
            lines.append(f"• {title} <i>({src})</i>")

    if dashboard_url and dashboard_url.startswith(("https://", "http://")):
        lines += ["", f'🔗 <a href="{html.escape(dashboard_url)}">Mở Dashboard QuantPulse VN</a>']

    msg = "\n".join(lines)
    if len(msg) > TELEGRAM_MAX_LEN:
        msg = msg[: TELEGRAM_MAX_LEN - 20] + "\n…"
    return msg


def send_telegram(token: str, chat_id: str, text_html: str) -> bool:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text_html,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    for attempt in range(2):
        try:
            resp = requests.post(url, json=payload, timeout=15)
            if resp.status_code == 200:
                print("Đã gửi cảnh báo Telegram thành công.")
                return True
            print(f"Telegram HTTP {resp.status_code} (lần {attempt + 1}): {resp.text[:160]}")
        except requests.RequestException as exc:
            print(f"Lỗi kết nối Telegram (lần {attempt + 1}): {exc}")
        time.sleep(1.5)
    return False


def main():
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    dashboard_url = os.environ.get("DASHBOARD_URL", "").strip()

    if not token or not chat_id:
        print(
            "Bỏ qua Trạm 4 (Telegram): chưa cấu hình Secret TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID."
        )
        return

    print(f"=== [{VERSION}] BẮT ĐẦU TRẠM 4 — GỬI CẢNH BÁO TELEGRAM ===")
    engine = make_engine()
    with engine.connect() as conn:
        ind_df = pd.read_sql(
            """
            SELECT i.*
            FROM indicators i
            JOIN (
                SELECT ticker, MAX(trading_date) AS max_d
                FROM indicators GROUP BY ticker
            ) m ON i.ticker = m.ticker AND i.trading_date = m.max_d
            """,
            conn,
        )
        summary_df = pd.read_sql(
            "SELECT * FROM market_daily_summary ORDER BY trading_date DESC LIMIT 1", conn
        )
        try:
            news_df = pd.read_sql(
                "SELECT title, source, sentiment FROM market_news "
                "WHERE ticker = 'MARKET' ORDER BY published_at DESC LIMIT 3",
                conn,
            )
        except Exception:
            news_df = pd.DataFrame()

    if ind_df.empty or summary_df.empty:
        print("Không có dữ liệu mới để gửi Telegram.")
        return

    msg = build_telegram_message(
        ind_df, summary_df.iloc[0].to_dict(), news_df, dashboard_url
    )
    ok = send_telegram(token, chat_id, msg)
    if not ok:
        print("Cảnh báo: Không gửi được Telegram (không làm hỏng pipeline).")


if __name__ == "__main__":
    main()
