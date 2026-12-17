import json
import math
import os
import re
import shutil
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from config import (
    APP_NAME,
    CHART_SESSIONS,
    INLINE_CHART_LIMIT,
    MARKET_SCOPE,
    OBSIDIAN_TICKER_LIMIT,
    OBSIDIAN_TOP_N,
    VERSION,
    VN_TZ,
    make_engine,
)

PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"
USER_NOTES_START = "<!-- USER_NOTES_START -->"
USER_NOTES_END = "<!-- USER_NOTES_END -->"


def _r(val, digits=2):
    if val is None or pd.isna(val):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _i(val):
    if val is None or pd.isna(val):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return int(round(f))


def _s(val, default=""):
    if val is None or pd.isna(val):
        return default
    return str(val).strip()


def _safe_url(url: str) -> str:
    u = _s(url)
    return u if u.startswith(("https://", "http://")) else ""


def _safe_json_for_script(obj) -> str:
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return raw.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _yaml_scalar(val) -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    s = str(val).replace("\r", " ").replace("\n", " ").strip()
    if s == "":
        return '""'
    escaped = s.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def shard_key_for_ticker(ticker: str) -> str:
    t = _s(ticker).upper()
    if t and "A" <= t[0] <= "Z":
        return t[0]
    return "0"


def _compute_benchmarks(bench_df: pd.DataFrame) -> dict:
    out = {}
    if bench_df is None or bench_df.empty:
        return out
    b = bench_df.copy()
    if "symbol" not in b.columns:
        b["symbol"] = "VNINDEX"
    b["d"] = b["trading_date"].astype(str).str.slice(0, 10)
    b["close"] = pd.to_numeric(b["close"], errors="coerce")
    for sym, grp in b.groupby("symbol"):
        grp = grp.dropna(subset=["close"]).sort_values("d").reset_index(drop=True)
        if grp.empty:
            continue
        last_c = float(grp["close"].iloc[-1])
        p1 = (last_c / float(grp["close"].iloc[-2]) - 1.0) * 100.0 if len(grp) >= 2 and grp["close"].iloc[-2] > 0 else None
        p20 = (last_c / float(grp["close"].iloc[-21]) - 1.0) * 100.0 if len(grp) >= 21 and grp["close"].iloc[-21] > 0 else None
        p60 = (last_c / float(grp["close"].iloc[-61]) - 1.0) * 100.0 if len(grp) >= 61 and grp["close"].iloc[-61] > 0 else None
        out[str(sym)] = {
            "symbol": str(sym),
            "date": str(grp["d"].iloc[-1]),
            "close": _r(last_c, 2),
            "pct_1d": _r(p1, 2),
            "pct_20d": _r(p20, 2),
            "pct_60d": _r(p60, 2),
        }
    return out


def _compute_sectors(latest_rows: list) -> list:
    if not latest_rows:
        return []
    df = pd.DataFrame(latest_rows)
    sectors = []
    for sec, grp in df.groupby("sector"):
        cnt = int(len(grp))
        above20 = int((grp["ma20"].notna() & grp["close"].notna() & (grp["close"] > grp["ma20"])).sum())
        top_row = grp.sort_values(
            ["composite_score", "avg_val_20d"], ascending=[False, False], na_position="last"
        ).iloc[0]
        sectors.append(
            {
                "sector": str(sec),
                "count": cnt,
                "pct_1d": _r(grp["pct_1d"].mean(), 2),
                "pct_5d": _r(grp["pct_5d"].mean(), 2),
                "pct_20d": _r(grp["pct_20d"].mean(), 2),
                "above_ma20_pct": _r(above20 / cnt * 100.0 if cnt else None, 1),
                "avg_val_20d_sum": _r(grp["avg_val_20d"].sum(min_count=1), 1),
                "foreign_5d_sum": _r(grp["foreign_net_5d_bn"].sum(min_count=1), 2),
                "prop_5d_sum": _r(grp["prop_net_5d_bn"].sum(min_count=1), 2),
                "avg_quant": _r(grp["quant_score"].mean(), 1),
                "avg_composite": _r(grp["composite_score"].mean(), 1),
                "avg_pe": _r(grp.loc[grp["pe"].notna() & (grp["pe"] > 0) & (grp["pe"] < 100), "pe"].median(), 1),
                "avg_roe": _r(grp.loc[grp["roe"].notna() & (grp["roe"] > -100) & (grp["roe"] < 150), "roe"].median(), 1),
                "bull_count": int((grp["composite_score"] >= 60).sum()),
                "breakout_count": int(grp["patterns"].apply(lambda p: "Breakout KL" in (p or [])).sum()),
                "top_ticker": str(top_row["ticker"]),
            }
        )
    sectors.sort(key=lambda x: (x["avg_composite"] if x["avg_composite"] is not None else -1, x["count"]), reverse=True)
    return sectors


def build_payload_and_shards(
    prices_df: pd.DataFrame,
    ind_df: pd.DataFrame,
    bench_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    bt_df: pd.DataFrame,
    news_df: pd.DataFrame,
    universe_df: pd.DataFrame = None,
    inline_limit: int = INLINE_CHART_LIMIT,
    chart_sessions: int = CHART_SESSIONS,
) -> tuple:
    """Tạo payload gọn nhẹ cho index.html (nhúng inline_limit mã thanh khoản đầu) + shards lazy-load."""
    if ind_df is None or ind_df.empty:
        raise ValueError("Bảng indicators trống, không thể dựng Dashboard.")

    work_ind = ind_df.copy()
    work_ind["d_str"] = work_ind["trading_date"].astype(str).str.slice(0, 10)
    work_ind = work_ind.sort_values(["ticker", "d_str"])
    if chart_sessions and chart_sessions > 0:
        work_ind = work_ind.groupby("ticker", sort=False).tail(chart_sessions).reset_index(drop=True)

    all_dates = sorted(work_ind["d_str"].unique().tolist())
    date_idx = {d: idx for idx, d in enumerate(all_dates)}
    latest_date = all_dates[-1] if all_dates else datetime.now(VN_TZ).strftime("%Y-%m-%d")

    meta_map = {}
    if universe_df is not None and not universe_df.empty:
        for row in universe_df.drop_duplicates("ticker").to_dict("records"):
            meta_map[str(row["ticker"]).upper()] = {
                "company_name": _s(row.get("company_name")),
                "exchange": _s(row.get("exchange")).upper(),
                "sector": _s(row.get("sector")),
            }

    # Chuẩn bị map OHLCV theo (ticker, date) chỉ trong phạm vi all_dates
    p_map = {}
    source_counts = {}
    if prices_df is not None and not prices_df.empty:
        p_tmp = prices_df.copy()
        p_tmp["d"] = p_tmp["trading_date"].astype(str).str.slice(0, 10)
        if all_dates:
            min_d = all_dates[0]
            p_tmp = p_tmp[p_tmp["d"] >= min_d]
        if "source" in p_tmp.columns:
            src_latest = p_tmp.sort_values("d").groupby("ticker").tail(1)
            source_counts = src_latest["source"].fillna("unknown").value_counts().to_dict()
        for row in p_tmp.itertuples(index=False):
            p_map[(row.ticker, row.d)] = (
                _r(row.open, 2),
                _r(row.high, 2),
                _r(row.low, 2),
                _r(row.close, 2),
                _i(row.volume),
            )

    all_series = {}
    insights = {}
    latest_rows = []
    session_counts = []

    for ticker, g in work_ind.groupby("ticker", sort=True):
        g = g.sort_values("d_str").reset_index(drop=True)
        session_counts.append(len(g))
        d_strs = g["d_str"].tolist()
        idxs = [date_idx[d] for d in d_strs]

        o_arr, h_arr, l_arr, c_arr, v_arr = [], [], [], [], []
        for d, c_raw, v_raw in zip(d_strs, g["close"], g["volume"]):
            px = p_map.get((ticker, d))
            c_val = _r(c_raw, 2)
            v_val = _i(v_raw)
            if px is not None:
                o_arr.append(px[0] if px[0] is not None else c_val)
                h_arr.append(px[1] if px[1] is not None else c_val)
                l_arr.append(px[2] if px[2] is not None else c_val)
                c_arr.append(c_val if c_val is not None else px[3])
                v_arr.append(px[4] if px[4] is not None else v_val)
            else:
                o_arr.append(c_val)
                h_arr.append(c_val)
                l_arr.append(c_val)
                c_arr.append(c_val)
                v_arr.append(v_val)

        all_series[ticker] = {
            "i": idxs,
            "o": o_arr,
            "h": h_arr,
            "l": l_arr,
            "c": c_arr,
            "v": v_arr,
            "m20": [_r(x, 2) for x in g["ma20"]],
            "m50": [_r(x, 2) for x in g["ma50"]],
            "m200": [_r(x, 2) for x in g["ma200"]],
            "bu": [_r(x, 2) for x in g["bb_upper"]],
            "bl": [_r(x, 2) for x in g["bb_lower"]],
            "r": [_r(x, 1) for x in g["rsi_14"]],
            "mf": [_r(x, 1) for x in g["mfi_14"]],
            "cf": [_r(x, 3) for x in g["cmf_20"]],
            "ax": [_r(x, 1) for x in g["adx_14"]],
            "pd": [_r(x, 1) for x in g["plus_di_14"]],
            "md": [_r(x, 1) for x in g["minus_di_14"]],
            "mc": [_r(x, 2) for x in g["macd"]],
            "ms": [_r(x, 2) for x in g["macd_signal"]],
            "mh": [_r(x, 2) for x in g["macd_hist"]],
        }

        last = g.iloc[-1]
        meta = meta_map.get(str(ticker).upper(), {})
        pats = [p.strip() for p in _s(last.get("patterns")).split(",") if p.strip()]
        q_score = _i(last.get("quant_score")) or 0
        c_score = _i(last.get("composite_score")) if pd.notna(last.get("composite_score")) else q_score
        ex = _s(last.get("exchange")) or meta.get("exchange") or "HOSE"
        sec = _s(last.get("sector")) or meta.get("sector") or "Khác"

        info = {
            "ticker": str(ticker),
            "company_name": meta.get("company_name", ""),
            "exchange": ex.upper(),
            "sector": sec,
            "date": _s(last.get("d_str")),
            "close": _r(last.get("close"), 2),
            "volume": _i(last.get("volume")),
            "avg_val_20d": _r(last.get("avg_val_20d"), 2),
            "ma20": _r(last.get("ma20"), 2),
            "ma50": _r(last.get("ma50"), 2),
            "ma200": _r(last.get("ma200"), 2),
            "pct_1d": _r(last.get("pct_1d"), 2),
            "pct_5d": _r(last.get("pct_5d"), 2),
            "pct_20d": _r(last.get("pct_20d"), 2),
            "pct_60d": _r(last.get("pct_60d"), 2),
            "vol_ratio": _r(last.get("vol_ratio"), 2),
            "high_52w": _r(last.get("high_52w"), 2),
            "low_52w": _r(last.get("low_52w"), 2),
            "pct_from_52w": _r(last.get("pct_from_high_52w"), 2),
            "support_20d": _r(last.get("support_20d"), 2),
            "resistance_20d": _r(last.get("resistance_20d"), 2),
            "stop_loss_atr": _r(last.get("stop_loss_atr"), 2),
            "target_atr": _r(last.get("target_atr"), 2),
            "rr_ratio": _r(last.get("rr_ratio"), 2),
            "rsi": _r(last.get("rsi_14"), 1),
            "rsi_label": _s(last.get("rsi_label")),
            "mfi": _r(last.get("mfi_14"), 1),
            "mfi_label": _s(last.get("mfi_label")),
            "cmf": _r(last.get("cmf_20"), 3),
            "cmf_label": _s(last.get("cmf_label")),
            "adx": _r(last.get("adx_14"), 1),
            "plus_di": _r(last.get("plus_di_14"), 1),
            "minus_di": _r(last.get("minus_di_14"), 1),
            "adx_label": _s(last.get("adx_label")),
            "macd": _r(last.get("macd"), 2),
            "macd_signal": _r(last.get("macd_signal"), 2),
            "macd_hist": _r(last.get("macd_hist"), 2),
            "bb_pct_b": _r(last.get("bb_pct_b"), 2),
            "bb_width": _r(last.get("bb_width"), 2),
            "atr_14": _r(last.get("atr_14"), 2),
            "atr_pct": _r(last.get("atr_pct"), 2),
            "rs_20d": _r(last.get("rs_20d"), 2),
            "rs_60d": _r(last.get("rs_60d"), 2),
            "pe": _r(last.get("pe"), 2),
            "pb": _r(last.get("pb"), 2),
            "eps": _r(last.get("eps"), 1),
            "roe": _r(last.get("roe"), 2),
            "roa": _r(last.get("roa"), 2),
            "market_cap": _r(last.get("market_cap"), 1),
            "rev_growth_yoy": _r(last.get("rev_growth_yoy"), 2),
            "profit_growth_yoy": _r(last.get("profit_growth_yoy"), 2),
            "debt_to_equity": _r(last.get("debt_to_equity"), 2),
            "dividend_yield": _r(last.get("dividend_yield"), 2),
            "foreign_net_bn": _r(last.get("foreign_net_bn"), 2),
            "foreign_net_5d_bn": _r(last.get("foreign_net_5d_bn"), 2),
            "foreign_net_20d_bn": _r(last.get("foreign_net_20d_bn"), 2),
            "foreign_room_pct": _r(last.get("foreign_room_pct"), 2),
            "prop_net_bn": _r(last.get("prop_net_bn"), 2),
            "prop_net_5d_bn": _r(last.get("prop_net_5d_bn"), 2),
            "s_trend": _i(last.get("score_trend")) or 0,
            "s_mom": _i(last.get("score_momentum")) or 0,
            "s_flow": _i(last.get("score_flow")) or 0,
            "s_rs": _i(last.get("score_rs")) or 0,
            "quant_score": q_score,
            "score": q_score,
            "fund_score": _r(last.get("fundamental_score"), 1),
            "inst_score": _r(last.get("inst_flow_score"), 1),
            "composite_score": c_score,
            "signal": _s(last.get("signal_badge")),
            "composite_badge": _s(last.get("composite_badge")) or _s(last.get("signal_badge")),
            "patterns": pats,
            "pat_str": ", ".join(pats),
            "insight": _s(last.get("insight_text")),
        }
        insights[str(ticker)] = info
        latest_rows.append(info)

    # Sắp xếp danh sách mã theo Composite -> Thanh khoản -> Tên mã
    ranked_rows = sorted(
        latest_rows,
        key=lambda r: (
            r["composite_score"] if r["composite_score"] is not None else -1,
            r["avg_val_20d"] if r["avg_val_20d"] is not None else -1,
            r["quant_score"] if r["quant_score"] is not None else -1,
        ),
        reverse=True,
    )
    ordered_tickers = [r["ticker"] for r in ranked_rows]

    # Chọn inline_limit mã thanh khoản đầu nhúng thẳng vào index.html; phần còn lại tách shards
    liq_ranked = sorted(
        latest_rows,
        key=lambda r: (
            r["avg_val_20d"] if r["avg_val_20d"] is not None else -1.0,
            r["composite_score"] if r["composite_score"] is not None else -1,
            r["ticker"],
        ),
        reverse=True,
    )
    inline_limit = max(0, int(inline_limit))
    inline_set = {r["ticker"] for r in liq_ranked[:inline_limit]}
    inline_tickers = [r["ticker"] for r in liq_ranked[:inline_limit]]

    inline_series = {}
    shards = {}
    for tk, s_data in all_series.items():
        if tk in inline_set:
            inline_series[tk] = s_data
        else:
            sk = shard_key_for_ticker(tk)
            shards.setdefault(sk, {})[tk] = s_data

    # Tin tức (tối đa 15 bài MARKET, 4 bài mỗi mã để giữ HTML nhẹ)
    news_map = {}
    total_news = 0
    if news_df is not None and not news_df.empty:
        nd = news_df.copy()
        if "published_at" in nd.columns:
            nd = nd.sort_values("published_at", ascending=False)
        total_news = int(len(nd))
        for tk, grp in nd.groupby("ticker"):
            lim = 15 if str(tk) == "MARKET" else 4
            items = []
            for r in grp.head(lim).to_dict("records"):
                items.append(
                    {
                        "t": _s(r.get("title")),
                        "s": _s(r.get("summary"))[:220],
                        "u": _safe_url(r.get("url")),
                        "src": _s(r.get("source")),
                        "dt": _s(r.get("published_at"))[:16],
                        "sent": _s(r.get("sentiment"), "Trung tính"),
                    }
                )
            news_map[str(tk)] = items

    # Breadth / market_daily_summary
    breadth = []
    if summary_df is not None and not summary_df.empty:
        sd = summary_df.sort_values("trading_date").tail(chart_sessions)
        for r in sd.to_dict("records"):
            tot = _i(r.get("total_tickers")) or 0
            a50 = _i(r.get("above_ma50")) or 0
            a200 = _i(r.get("above_ma200")) or 0
            breadth.append(
                {
                    "d": _s(r.get("trading_date"))[:10],
                    "total": tot,
                    "hose": _i(r.get("hose_count")) or 0,
                    "hnx": _i(r.get("hnx_count")) or 0,
                    "upcom": _i(r.get("upcom_count")) or 0,
                    "b20": _r(r.get("breadth_ma20_pct"), 1),
                    "b50": _r(a50 / tot * 100.0 if tot else None, 1),
                    "b200": _r(a200 / tot * 100.0 if tot else None, 1),
                    "bull": _i(r.get("bull_count")) or 0,
                    "neutral": _i(r.get("neutral_count")) or 0,
                    "bear": _i(r.get("bear_count")) or 0,
                    "oversold": _i(r.get("oversold_count")) or 0,
                    "breakout": _i(r.get("breakout_count")) or 0,
                    "avg_score": _r(r.get("avg_score"), 1),
                    "f_net": _r(r.get("foreign_net_total_bn"), 2),
                    "p_net": _r(r.get("prop_net_total_bn"), 2),
                    "vni": _r(r.get("vni_close"), 2),
                    "vni_p1d": _r(r.get("vni_pct_1d"), 2),
                    "regime": _s(r.get("regime_label"), "N/A"),
                }
            )

    backtest = []
    if bt_df is not None and not bt_df.empty:
        for r in bt_df.to_dict("records"):
            backtest.append(
                {
                    "bucket": _s(r.get("bucket")),
                    "n5": _i(r.get("sample_5d")) or 0,
                    "r5": _r(r.get("avg_ret_5d"), 2),
                    "w5": _r(r.get("win_rate_5d"), 1),
                    "n10": _i(r.get("sample_10d")) or 0,
                    "r10": _r(r.get("avg_ret_10d"), 2),
                    "w10": _r(r.get("win_rate_10d"), 1),
                    "n20": _i(r.get("sample_20d")) or 0,
                    "r20": _r(r.get("avg_ret_20d"), 2),
                    "w20": _r(r.get("win_rate_20d"), 1),
                }
            )

    ex_counts = {"HOSE": 0, "HNX": 0, "UPCOM": 0}
    fund_count = 0
    flow_count = 0
    for r in latest_rows:
        ex = r["exchange"]
        if ex in ex_counts:
            ex_counts[ex] += 1
        if r["pe"] is not None or r["pb"] is not None or r["roe"] is not None:
            fund_count += 1
        if r["foreign_net_5d_bn"] is not None or r["foreign_net_bn"] is not None or r["prop_net_5d_bn"] is not None:
            flow_count += 1

    payload = {
        "app": APP_NAME,
        "version": VERSION,
        "updated": datetime.now(VN_TZ).strftime("%Y-%m-%d %H:%M"),
        "latest_date": latest_date,
        "dates": all_dates,
        "tickers": ordered_tickers,
        "inline_tickers": inline_tickers,
        "shard_keys": sorted(shards.keys()),
        "bench": _compute_benchmarks(bench_df),
        "breadth": breadth,
        "sectors": _compute_sectors(latest_rows),
        "backtest": backtest,
        "insights": insights,
        "series": inline_series,
        "news": news_map,
        "health": {
            "scope": MARKET_SCOPE,
            "total_tickers": len(ordered_tickers),
            "hose_count": ex_counts["HOSE"],
            "hnx_count": ex_counts["HNX"],
            "upcom_count": ex_counts["UPCOM"],
            "inline_charts": len(inline_series),
            "shard_count": len(shards),
            "median_sessions": int(np.median(session_counts)) if session_counts else 0,
            "fund_count": fund_count,
            "flow_count": flow_count,
            "total_news": total_news,
            "sources": {str(k): int(v) for k, v in source_counts.items()},
        },
    }
    return payload, shards


def build_payload(
    prices_df: pd.DataFrame,
    ind_df: pd.DataFrame,
    bench_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    bt_df: pd.DataFrame,
    news_df: pd.DataFrame,
    universe_df: pd.DataFrame = None,
    inline_limit: int = INLINE_CHART_LIMIT,
    chart_sessions: int = CHART_SESSIONS,
) -> dict:
    payload, _ = build_payload_and_shards(
        prices_df,
        ind_df,
        bench_df,
        summary_df,
        bt_df,
        news_df,
        universe_df=universe_df,
        inline_limit=inline_limit,
        chart_sessions=chart_sessions,
    )
    return payload


def write_shards(shards: dict, shards_dir: str) -> int:
    os.makedirs(shards_dir, exist_ok=True)
    # Xóa shard cũ không còn dùng
    for fn in os.listdir(shards_dir):
        if fn.endswith(".json"):
            os.remove(os.path.join(shards_dir, fn))
    written = 0
    for key, mapping in sorted(shards.items()):
        path = os.path.join(shards_dir, f"{key}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(mapping, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        written += 1
    return written


PAGE_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>QuantPulse VN __VERSION__ — Dashboard Chứng khoán Việt Nam</title>
<script src="__PLOTLY_CDN__" defer></script>
<style>
:root{
  --bg:#f4f6fa;--card:#ffffff;--fg:#0f172a;--muted:#64748b;--border:#e2e8f0;
  --accent:#1d4ed8;--accent-soft:#eff6ff;--up:#059669;--down:#dc2626;--warn:#d97706;
  --grid:#e2e8f0;--shadow:0 1px 3px rgba(15,23,42,.06);
}
[data-theme="dark"]{
  --bg:#0b1120;--card:#111827;--fg:#e2e8f0;--muted:#94a3b8;--border:#1f2937;
  --accent:#60a5fa;--accent-soft:#1e293b;--up:#34d399;--down:#f87171;--warn:#fbbf24;
  --grid:#1f2937;--shadow:none;
}
*{box-sizing:border-box}
body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;background:var(--bg);color:var(--fg);font-size:13.5px;line-height:1.45}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
.wrap{max-width:1440px;margin:0 auto;padding:12px 16px 40px}
.topbar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;background:var(--card);border:1px solid var(--border);border-radius:12px;padding:12px 16px;box-shadow:var(--shadow);margin-bottom:12px}
.brand{display:flex;align-items:center;gap:10px}
.brand h1{margin:0;font-size:18px;letter-spacing:-.2px}
.pill{font-size:11px;font-weight:700;padding:2px 8px;border-radius:999px;background:var(--accent-soft);color:var(--accent);border:1px solid var(--border)}
.top-meta{display:flex;flex-wrap:wrap;gap:10px;align-items:center;color:var(--muted);font-size:12px}
.btn{cursor:pointer;border:1px solid var(--border);background:var(--card);color:var(--fg);padding:6px 11px;border-radius:8px;font-size:12.5px;font-weight:600}
.btn:hover{border-color:var(--accent);color:var(--accent)}
.btn.primary{background:var(--accent);color:#fff;border-color:var(--accent)}
.btn.primary:hover{opacity:.92;color:#fff}
.btn.active{background:var(--accent-soft);border-color:var(--accent);color:var(--accent)}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:10px;margin-bottom:12px}
.kpi{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:10px 12px;box-shadow:var(--shadow)}
.kpi .k{font-size:11.5px;color:var(--muted)}
.kpi .v{font-size:18px;font-weight:700;margin-top:2px}
.kpi .s{font-size:11.5px;color:var(--muted);margin-top:2px}
.tabs{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px}
.tab{cursor:pointer;border:1px solid var(--border);background:var(--card);color:var(--muted);padding:8px 13px;border-radius:9px;font-weight:600;font-size:13px}
.tab.active{background:var(--accent);color:#fff;border-color:var(--accent)}
.panel{display:none}
.panel.active{display:block}
.card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:14px;box-shadow:var(--shadow);margin-bottom:12px}
.card h2{margin:0 0 10px;font-size:15px}
.card h3{margin:0 0 8px;font-size:13.5px}
.controls{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px}
input,select{border:1px solid var(--border);background:var(--card);color:var(--fg);padding:6px 9px;border-radius:8px;font-size:13px}
input[type="search"],input[type="text"]{min-width:170px}
.grid-2{display:grid;grid-template-columns:minmax(0,2.2fr) minmax(300px,1fr);gap:12px}
.grid-eq{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px}
@media(max-width:980px){.grid-2{grid-template-columns:1fr}}
.stat-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:8px;margin-bottom:10px}
.lv{border:1px solid var(--border);border-radius:8px;padding:8px 10px;background:var(--bg)}
.lv .k{font-size:11px;color:var(--muted)}
.lv .v{font-size:14px;font-weight:700;margin-top:2px}
.tbl-wrap{overflow-x:auto;border:1px solid var(--border);border-radius:10px}
table{width:100%;border-collapse:collapse;font-size:12.5px}
th,td{padding:7px 8px;border-bottom:1px solid var(--border);text-align:right;white-space:nowrap}
th.l,td.l{text-align:left}
thead th{background:var(--bg);color:var(--muted);font-weight:700;position:sticky;top:0;cursor:pointer;user-select:none}
tbody tr:hover{background:var(--accent-soft)}
.pos{color:var(--up);font-weight:600}
.neg{color:var(--down);font-weight:600}
.neu{color:var(--muted)}
.badge{display:inline-block;padding:2px 7px;border-radius:999px;font-size:11px;font-weight:700;border:1px solid transparent}
.b-strong-up{background:rgba(5,150,105,.15);color:var(--up);border-color:rgba(5,150,105,.3)}
.b-up{background:rgba(16,185,129,.12);color:var(--up)}
.b-mid{background:rgba(100,116,139,.14);color:var(--muted)}
.b-down{background:rgba(217,119,6,.15);color:var(--warn)}
.b-strong-down{background:rgba(220,38,38,.15);color:var(--down)}
.pager{display:flex;flex-wrap:wrap;gap:6px;align-items:center;justify-content:space-between;margin-top:10px;font-size:12.5px;color:var(--muted)}
.pager-btns{display:flex;gap:4px;align-items:center}
.news-item{padding:8px 0;border-bottom:1px solid var(--border)}
.news-item:last-child{border-bottom:none}
.news-meta{font-size:11px;color:var(--muted);margin-top:2px}
.notice{font-size:12px;color:var(--muted);padding:6px 10px;border-radius:8px;background:var(--bg);border:1px dashed var(--border);margin-bottom:8px}
.insight-box{background:var(--accent-soft);border-left:3px solid var(--accent);border-radius:6px;padding:10px 12px;font-size:12.8px;margin-bottom:10px}
.chips{display:flex;flex-wrap:wrap;gap:5px;margin-top:6px}
.chip{font-size:11px;padding:2px 8px;border-radius:6px;background:var(--bg);border:1px solid var(--border)}
.tk-link{cursor:pointer;color:var(--accent);font-weight:700}
.tk-link:hover{text-decoration:underline}
.chart-box{width:100%;min-height:120px}
.footer{text-align:center;color:var(--muted);font-size:11.5px;margin-top:16px}
</style>
</head>
<body>
<div class="wrap">
  <header class="topbar">
    <div class="brand">
      <h1>QuantPulse VN</h1>
      <span class="pill">__VERSION__</span>
      <span class="pill" id="scope-pill">ALL</span>
    </div>
    <div class="top-meta">
      <span>Phiên: <strong id="hdr-date">—</strong></span>
      <span>Cập nhật: <strong>__UPDATED__</strong> (VN)</span>
      <button class="btn" id="theme-toggle" onclick="toggleTheme()">🌙 Tối</button>
    </div>
  </header>

  <section class="kpis" id="kpi-row"></section>

  <nav class="tabs" id="main-tabs">
    <button class="tab active" data-tab="stock">1. Phân tích mã</button>
    <button class="tab" data-tab="sectors">2. Ngành &amp; So sánh</button>
    <button class="tab" data-tab="screener">3. Bộ lọc Pro</button>
    <button class="tab" data-tab="fundamentals">4. Cơ bản &amp; Định giá</button>
    <button class="tab" data-tab="flow">5. Khối ngoại &amp; Tự doanh</button>
    <button class="tab" data-tab="verify">6. Kiểm chứng &amp; Hệ thống</button>
  </nav>

  <!-- TAB 1: PHÂN TÍCH MÃ -->
  <section class="panel active" id="panel-stock">
    <div class="card">
      <div class="controls">
        <label for="tk-search"><strong>Chọn mã:</strong></label>
        <input type="search" id="tk-search" list="tk-datalist" placeholder="Gõ mã (vd: FPT, HPG, VCB)..." onchange="onSearchTicker(this.value)" onkeydown="if(event.key==='Enter')onSearchTicker(this.value)">
        <datalist id="tk-datalist"></datalist>
        <select id="tk-range" onchange="renderChart()">
          <option value="60">60 phiên</option>
          <option value="120" selected>120 phiên</option>
          <option value="180">180 phiên</option>
        </select>
        <label><input type="checkbox" id="chk-ma" checked onchange="renderChart()"> MA20/50/200</label>
        <label><input type="checkbox" id="chk-bb" onchange="renderChart()"> Bollinger</label>
        <span id="shard-status" class="pill" style="display:none"></span>
      </div>
      <div id="tk-header" style="margin-bottom:8px"></div>
      <div class="grid-2">
        <div>
          <div id="chart-price" class="chart-box" style="min-height:420px"></div>
          <div id="chart-sub" class="chart-box" style="min-height:220px"></div>
          <div id="chart-macd" class="chart-box" style="min-height:170px"></div>
        </div>
        <div>
          <div class="insight-box" id="tk-insight">Đang tải...</div>
          <h3>Điểm tổng hợp &amp; 4 trụ cột KT</h3>
          <div class="stat-grid" id="tk-scores"></div>
          <h3>Kế hoạch giao dịch (ATR / 20P)</h3>
          <div class="stat-grid" id="tk-levels"></div>
          <h3>Chỉ số Cơ bản &amp; Khối ngoại</h3>
          <div class="stat-grid" id="tk-fund-flow"></div>
          <h3>Tin tức liên quan</h3>
          <div id="tk-news"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: NGÀNH & SO SÁNH -->
  <section class="panel" id="panel-sectors">
    <div class="card">
      <h2>Sức mạnh các nhóm ngành</h2>
      <div id="chart-sector" class="chart-box" style="min-height:330px"></div>
      <div class="tbl-wrap" style="margin-top:10px">
        <table>
          <thead><tr>
            <th class="l">Ngành</th><th>Số mã</th><th>% 1P</th><th>% 20P</th>
            <th>%&gt;MA20</th><th>GTGD 20P (tỷ)</th><th>Ngoại 5P (tỷ)</th>
            <th>Composite TB</th><th>P/E TV</th><th>ROE TV</th><th>Breakout</th><th class="l">Dẫn dắt</th>
          </tr></thead>
          <tbody id="sec-tbody"></tbody>
        </table>
      </div>
    </div>
    <div class="card">
      <h2>So sánh hiệu suất chuẩn hóa (gốc 100)</h2>
      <div class="controls">
        <input type="text" id="cmp-input" placeholder="Nhập tối đa 4 mã, cách nhau dấu phẩy (vd: FPT,HPG,VCB,SSI)" style="min-width:340px">
        <button class="btn primary" onclick="renderCompare()">So sánh</button>
        <span id="cmp-status" class="neu" style="font-size:12px"></span>
      </div>
      <div id="chart-compare" class="chart-box" style="min-height:360px"></div>
    </div>
  </section>

  <!-- TAB 3: BỘ LỌC PRO -->
  <section class="panel" id="panel-screener">
    <div class="card">
      <div class="controls" id="preset-bar">
        <button class="btn active" data-preset="all" onclick="setPreset('all')">Tất cả</button>
        <button class="btn" data-preset="top_comp" onclick="setPreset('top_comp')">Top Composite ≥70</button>
        <button class="btn" data-preset="breakout" onclick="setPreset('breakout')">Breakout KL</button>
        <button class="btn" data-preset="oversold" onclick="setPreset('oversold')">Quá bán RSI ≤30</button>
        <button class="btn" data-preset="value" onclick="setPreset('value')">P/E &lt;12 &amp; ROE &gt;15%</button>
        <button class="btn" data-preset="foreign_buy" onclick="setPreset('foreign_buy')">Ngoại gom 5P</button>
        <button class="btn" data-preset="prop_buy" onclick="setPreset('prop_buy')">Tự doanh gom 5P</button>
      </div>
      <div class="controls">
        <input type="search" id="scr-q" placeholder="Tìm mã / tên / ngành..." oninput="resetPageAndRenderScreener()">
        <select id="scr-ex" onchange="resetPageAndRenderScreener()">
          <option value="">Tất cả sàn</option>
          <option value="HOSE">HOSE</option>
          <option value="HNX">HNX</option>
          <option value="UPCOM">UPCOM</option>
        </select>
        <select id="scr-sec" onchange="resetPageAndRenderScreener()"><option value="">Tất cả ngành</option></select>
        <label>GTGD 20P ≥ <input type="number" id="scr-liq" value="0" min="0" step="5" style="width:75px" oninput="resetPageAndRenderScreener()"> tỷ</label>
        <select id="scr-size" onchange="scrPageSize=+this.value;resetPageAndRenderScreener()">
          <option value="25">25 / trang</option>
          <option value="50" selected>50 / trang</option>
          <option value="100">100 / trang</option>
        </select>
        <button class="btn" onclick="exportCsv()">⬇ Xuất CSV</button>
      </div>
      <div class="tbl-wrap">
        <table>
          <thead id="scr-thead"><tr>
            <th class="l" data-k="ticker">Mã</th>
            <th class="l" data-k="exchange">Sàn</th>
            <th class="l" data-k="sector">Ngành</th>
            <th data-k="close">Giá</th>
            <th data-k="pct_1d">% 1P</th>
            <th data-k="pct_20d">% 20P</th>
            <th data-k="avg_val_20d">GTGD 20P</th>
            <th data-k="vol_ratio">Vol/20</th>
            <th data-k="rsi">RSI</th>
            <th data-k="cmf">CMF</th>
            <th data-k="pe">P/E</th>
            <th data-k="roe">ROE%</th>
            <th data-k="foreign_net_5d_bn">Ngoại 5P</th>
            <th data-k="quant_score">Quant</th>
            <th data-k="composite_score">Composite</th>
            <th class="l" data-k="composite_badge">Nhãn</th>
            <th class="l">Mẫu hình</th>
          </tr></thead>
          <tbody id="scr-tbody"></tbody>
        </table>
      </div>
      <div class="pager" id="scr-pager"></div>
    </div>
  </section>

  <!-- TAB 4: CƠ BẢN & ĐỊNH GIÁ -->
  <section class="panel" id="panel-fundamentals">
    <div class="kpis" id="fund-kpis"></div>
    <div class="card">
      <div class="controls" style="justify-content:space-between">
        <h2 style="margin:0">Phân tán Định giá vs Hiệu quả: P/E – ROE</h2>
        <div>
          <select id="fund-ex" onchange="fundPage=1;renderFundamentals()">
            <option value="">Tất cả sàn</option>
            <option value="HOSE">HOSE</option>
            <option value="HNX">HNX</option>
            <option value="UPCOM">UPCOM</option>
          </select>
          <select id="fund-sec" onchange="fundPage=1;renderFundamentals()"><option value="">Tất cả ngành</option></select>
          <label>GTGD 20P ≥ <input type="number" id="fund-liq" value="5" min="0" step="5" style="width:70px" oninput="fundPage=1;renderFundamentals()"> tỷ</label>
        </div>
      </div>
      <div id="chart-pe-roe" class="chart-box" style="min-height:400px"></div>
    </div>
    <div class="card">
      <h2>Bảng xếp hạng Cơ bản &amp; Định giá</h2>
      <div class="tbl-wrap">
        <table>
          <thead><tr>
            <th class="l">Mã</th><th class="l">Sàn</th><th class="l">Ngành</th>
            <th>Giá</th><th>Vốn hóa (tỷ)</th><th>P/E</th><th>P/B</th><th>EPS</th>
            <th>ROE%</th><th>ROA%</th><th>TT LN%</th><th>D/E</th><th>Cổ tức%</th>
            <th>Điểm CB</th><th>Composite</th>
          </tr></thead>
          <tbody id="fund-tbody"></tbody>
        </table>
      </div>
      <div class="pager" id="fund-pager"></div>
    </div>
  </section>

  <!-- TAB 5: KHỐI NGOẠI & TỰ DOANH -->
  <section class="panel" id="panel-flow">
    <div class="card">
      <h2>Lịch sử mua/bán ròng Khối ngoại &amp; Tự doanh toàn thị trường (tỷ VND)</h2>
      <div id="chart-flow" class="chart-box" style="min-height:330px"></div>
    </div>
    <div class="grid-eq">
      <div class="card">
        <h3>🟢 Top 20 Khối ngoại gom ròng (5 phiên)</h3>
        <div class="tbl-wrap"><table>
          <thead><tr><th class="l">Mã</th><th class="l">Sàn</th><th>1P (tỷ)</th><th>5P (tỷ)</th><th>20P (tỷ)</th><th>% 1P</th><th>Composite</th></tr></thead>
          <tbody id="fl-buy-tbody"></tbody>
        </table></div>
      </div>
      <div class="card">
        <h3>🔴 Top 20 Khối ngoại bán ròng (5 phiên)</h3>
        <div class="tbl-wrap"><table>
          <thead><tr><th class="l">Mã</th><th class="l">Sàn</th><th>1P (tỷ)</th><th>5P (tỷ)</th><th>20P (tỷ)</th><th>% 1P</th><th>Composite</th></tr></thead>
          <tbody id="fl-sell-tbody"></tbody>
        </table></div>
      </div>
    </div>
    <div class="card">
      <h3>🏦 Top 20 Tự doanh mua / bán ròng (5 phiên)</h3>
      <div class="grid-eq">
        <div class="tbl-wrap"><table>
          <thead><tr><th class="l">Mã</th><th class="l">Sàn</th><th>TD 1P (tỷ)</th><th>TD 5P (tỷ)</th><th>Ngoại 5P</th><th>Composite</th></tr></thead>
          <tbody id="pr-buy-tbody"></tbody>
        </table></div>
        <div class="tbl-wrap"><table>
          <thead><tr><th class="l">Mã</th><th class="l">Sàn</th><th>TD 1P (tỷ)</th><th>TD 5P (tỷ)</th><th>Ngoại 5P</th><th>Composite</th></tr></thead>
          <tbody id="pr-sell-tbody"></tbody>
        </table></div>
      </div>
    </div>
  </section>

  <!-- TAB 6: KIỂM CHỨNG & HỆ THỐNG -->
  <section class="panel" id="panel-verify">
    <div class="card">
      <h2>Kiểm chứng lịch sử điểm kỹ thuật (Backtest nội bộ)</h2>
      <div class="tbl-wrap">
        <table>
          <thead><tr>
            <th class="l">Nhóm tín hiệu</th>
            <th>Mẫu 5P</th><th>LN TB 5P</th><th>Thắng 5P</th>
            <th>Mẫu 10P</th><th>LN TB 10P</th><th>Thắng 10P</th>
            <th>Mẫu 20P</th><th>LN TB 20P</th><th>Thắng 20P</th>
          </tr></thead>
          <tbody id="bt-tbody"></tbody>
        </table>
      </div>
    </div>
    <div class="card">
      <h2>Độ rộng thị trường (% mã &gt; MA20 / MA50) vs VN-INDEX</h2>
      <div id="chart-breadth" class="chart-box" style="min-height:360px"></div>
    </div>
    <div class="card">
      <h2>Sức khỏe hệ thống &amp; Dữ liệu</h2>
      <div class="stat-grid" id="health-grid"></div>
    </div>
    <div class="card">
      <h2>Tin thị trường nổi bật (14 ngày)</h2>
      <div id="market-news-list"></div>
    </div>
  </section>

  <footer class="footer">QuantPulse VN __VERSION__ · Dữ liệu chỉ mang tính tham khảo phân tích định lượng, không phải khuyến nghị đầu tư.</footer>
</div>

<script>
const DATA = __PAYLOAD_JSON__;
let currentTicker = (DATA.inline_tickers && DATA.inline_tickers[0]) || DATA.tickers[0] || "";
const loadedShards = {};
const inflightShards = {};
let activePreset = "all";
let sortKey = "composite_score";
let sortDir = -1;
let scrPage = 1;
let scrPageSize = 50;
let fundPage = 1;
const fundPageSize = 40;

function escHtml(s){
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#39;");
}
function safeHref(u){
  const s = String(u ?? "").trim();
  return (s.startsWith("https://") || s.startsWith("http://")) ? escHtml(s) : "";
}
function fmtNum(v, d=2, sign=false){
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  const n = Number(v);
  return (sign && n > 0 ? "+" : "") + n.toLocaleString("en-US",{minimumFractionDigits:d,maximumFractionDigits:d});
}
function fmtPct(v, d=2){ return v === null || v === undefined ? "—" : fmtNum(v, d, true) + "%"; }
function clsPct(v){ if (v === null || v === undefined) return "neu"; return v > 0 ? "pos" : (v < 0 ? "neg" : "neu"); }
function scoreClass(s){
  const n = Number(s ?? 0);
  if (n >= 75) return "badge b-strong-up";
  if (n >= 60) return "badge b-up";
  if (n >= 45) return "badge b-mid";
  if (n >= 30) return "badge b-down";
  return "badge b-strong-down";
}
function themeColors(){
  const dark = document.documentElement.getAttribute("data-theme") === "dark";
  return {
    bg: dark ? "#111827" : "#ffffff",
    fg: dark ? "#e2e8f0" : "#0f172a",
    muted: dark ? "#94a3b8" : "#64748b",
    grid: dark ? "#1f2937" : "#e2e8f0",
    up: dark ? "#34d399" : "#059669",
    down: dark ? "#f87171" : "#dc2626",
  };
}
function plotlyReady(id){
  const el = document.getElementById(id);
  if (!el) return false;
  if (typeof Plotly === "undefined"){
    el.innerHTML = '<div class="notice">Không tải được thư viện biểu đồ Plotly (đang offline hoặc bị chặn CDN). Các bảng số liệu vẫn hoạt động bình thường.</div>';
    return false;
  }
  return true;
}

function shardKey(tk){
  const c = (tk || "").toUpperCase().charAt(0);
  return (c >= "A" && c <= "Z") ? c : "0";
}
async function ensureSeries(tk){
  if (DATA.series && DATA.series[tk]) return DATA.series[tk];
  const sk = shardKey(tk);
  if (loadedShards[sk]) return loadedShards[sk][tk] || null;
  if (!DATA.shard_keys || !DATA.shard_keys.includes(sk)) return null;
  if (!inflightShards[sk]){
    inflightShards[sk] = fetch(`data/s/${sk}.json`)
      .then(r => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); })
      .then(j => { loadedShards[sk] = j; return j; })
      .catch(err => { delete inflightShards[sk]; throw err; });
  }
  const shard = await inflightShards[sk];
  return shard[tk] || null;
}

function renderHeaderAndKpis(){
  document.getElementById("hdr-date").textContent = DATA.latest_date || "—";
  document.getElementById("scope-pill").textContent = (DATA.health && DATA.health.scope) || "ALL";
  const vni = (DATA.bench && DATA.bench.VNINDEX) || {};
  const vn30 = (DATA.bench && DATA.bench.VN30) || {};
  const b = (DATA.breadth && DATA.breadth.length) ? DATA.breadth[DATA.breadth.length - 1] : {};
  const h = DATA.health || {};
  const cards = [
    {k:"VN-INDEX", v:fmtNum(vni.close,2), s:`<span class="${clsPct(vni.pct_1d)}">${fmtPct(vni.pct_1d)}</span> · 20P ${fmtPct(vni.pct_20d,1)}`},
    {k:"VN30", v:fmtNum(vn30.close,2), s:`<span class="${clsPct(vn30.pct_1d)}">${fmtPct(vn30.pct_1d)}</span>`},
    {k:"Chế độ thị trường", v:escHtml(b.regime||"—"), s:`Độ rộng &gt;MA20: <strong>${fmtNum(b.b20,1)}%</strong>`},
    {k:"Phạm vi dữ liệu", v:`${h.total_tickers||0} mã`, s:`HOSE ${h.hose_count||0} · HNX ${h.hnx_count||0} · UPCOM ${h.upcom_count||0}`},
    {k:"Ngoại ròng (phiên cuối)", v:`<span class="${clsPct(b.f_net)}">${fmtNum(b.f_net,1,true)} tỷ</span>`, s:`Tự doanh: <span class="${clsPct(b.p_net)}">${fmtNum(b.p_net,1,true)} tỷ</span>`},
    {k:"Tín hiệu trong phiên", v:`${b.breakout||0} BO / ${b.oversold||0} OB`, s:`Tích cực ${b.bull||0} · Tiêu cực ${b.bear||0}`},
  ];
  document.getElementById("kpi-row").innerHTML = cards.map(c => `<div class="kpi"><div class="k">${c.k}</div><div class="v">${c.v}</div><div class="s">${c.s}</div></div>`).join("");
}

function populateSelects(){
  const dl = document.getElementById("tk-datalist");
  dl.innerHTML = DATA.tickers.map(t => `<option value="${escHtml(t)}">${escHtml((DATA.insights[t]||{}).company_name||"")}</option>`).join("");
  const secs = [...new Set(DATA.sectors.map(s => s.sector))].sort();
  ["scr-sec","fund-sec"].forEach(id => {
    const sel = document.getElementById(id);
    sel.innerHTML = '<option value="">Tất cả ngành</option>' + secs.map(s => `<option value="${escHtml(s)}">${escHtml(s)}</option>`).join("");
  });
}

function switchTab(name){
  document.querySelectorAll(".tab").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === "panel-" + name));
  if (name === "stock") renderChart();
  if (name === "sectors") { renderSectorChart(); renderCompare(); }
  if (name === "screener") renderScreener();
  if (name === "fundamentals") renderFundamentals();
  if (name === "flow") renderFlowTab();
  if (name === "verify") { renderVerifyTables(); renderBreadthChart(); }
}

function onSearchTicker(val){
  const tk = String(val || "").trim().toUpperCase().split(/\s+/)[0];
  if (DATA.insights[tk]) selectTicker(tk, true);
}

async function selectTicker(tk, switchToStock=false){
  if (!DATA.insights[tk]) return;
  currentTicker = tk;
  document.getElementById("tk-search").value = tk;
  try { history.replaceState(null, "", "#" + tk); } catch(e){}
  if (switchToStock) switchTab("stock");
  renderTickerDetails(tk);
  await renderChart();
}

function renderTickerDetails(tk){
  const r = DATA.insights[tk];
  if (!r) return;
  const patChips = (r.patterns || []).map(p => `<span class="chip">${escHtml(p)}</span>`).join("");
  document.getElementById("tk-header").innerHTML = `
    <div style="display:flex;flex-wrap:wrap;gap:10px;align-items:baseline">
      <strong style="font-size:20px">${escHtml(r.ticker)}</strong>
      <span class="pill">${escHtml(r.exchange)}</span>
      <span class="pill">${escHtml(r.sector)}</span>
      <span style="color:var(--muted)">${escHtml(r.company_name || "")}</span>
      <strong style="font-size:18px;margin-left:auto">${fmtNum(r.close,2)}</strong>
      <span class="${clsPct(r.pct_1d)}" style="font-size:14px">${fmtPct(r.pct_1d)}</span>
      <span class="${scoreClass(r.composite_score)}">${escHtml(r.composite_badge || r.signal)} (${r.composite_score}đ)</span>
    </div>
    ${patChips ? `<div class="chips">${patChips}</div>` : ""}`;
  document.getElementById("tk-insight").innerHTML = escHtml(r.insight || "Chưa có nhận định chi tiết.");
  document.getElementById("tk-scores").innerHTML = `
    <div class="lv"><div class="k">Composite</div><div class="v">${r.composite_score}/100</div></div>
    <div class="lv"><div class="k">Kỹ thuật (Quant)</div><div class="v">${r.quant_score}/100</div></div>
    <div class="lv"><div class="k">Cơ bản (BCTC)</div><div class="v">${r.fund_score !== null ? fmtNum(r.fund_score,1) : "—"}</div></div>
    <div class="lv"><div class="k">Dòng tiền TC</div><div class="v">${r.inst_score !== null ? fmtNum(r.inst_score,1) : "—"}</div></div>
    <div class="lv"><div class="k">Xu hướng</div><div class="v">${r.s_trend}/25</div></div>
    <div class="lv"><div class="k">Động lượng</div><div class="v">${r.s_mom}/25</div></div>
    <div class="lv"><div class="k">Dòng tiền KT</div><div class="v">${r.s_flow}/25</div></div>
    <div class="lv"><div class="k">Sức mạnh RS</div><div class="v">${r.s_rs}/25</div></div>`;
  document.getElementById("tk-levels").innerHTML = `
    <div class="lv"><div class="k">Hỗ trợ 20P</div><div class="v">${fmtNum(r.support_20d,2)}</div></div>
    <div class="lv"><div class="k">Kháng cự 20P</div><div class="v">${fmtNum(r.resistance_20d,2)}</div></div>
    <div class="lv"><div class="k">Cắt lỗ ATR</div><div class="v neg">${fmtNum(r.stop_loss_atr,2)}</div></div>
    <div class="lv"><div class="k">Mục tiêu ATR</div><div class="v pos">${fmtNum(r.target_atr,2)}</div></div>
    <div class="lv"><div class="k">Tỷ lệ R:R</div><div class="v">${fmtNum(r.rr_ratio,2)}</div></div>
    <div class="lv"><div class="k">GTGD TB 20P</div><div class="v">${fmtNum(r.avg_val_20d,1)} tỷ</div></div>`;
  document.getElementById("tk-fund-flow").innerHTML = `
    <div class="lv"><div class="k">P/E · P/B</div><div class="v">${fmtNum(r.pe,1)} · ${fmtNum(r.pb,2)}</div></div>
    <div class="lv"><div class="k">ROE · ROA</div><div class="v">${fmtNum(r.roe,1)}% · ${fmtNum(r.roa,1)}%</div></div>
    <div class="lv"><div class="k">EPS · Vốn hóa</div><div class="v">${fmtNum(r.eps,0)} · ${fmtNum(r.market_cap,0)} tỷ</div></div>
    <div class="lv"><div class="k">TT DT / LN YoY</div><div class="v">${fmtPct(r.rev_growth_yoy,1)} / ${fmtPct(r.profit_growth_yoy,1)}</div></div>
    <div class="lv"><div class="k">Ngoại 1P / 5P</div><div class="v ${clsPct(r.foreign_net_5d_bn)}">${fmtNum(r.foreign_net_bn,1,true)} / ${fmtNum(r.foreign_net_5d_bn,1,true)} tỷ</div></div>
    <div class="lv"><div class="k">Ngoại 20P / TD 5P</div><div class="v">${fmtNum(r.foreign_net_20d_bn,1,true)} / ${fmtNum(r.prop_net_5d_bn,1,true)} tỷ</div></div>`;
  const news = (DATA.news && DATA.news[tk]) || [];
  document.getElementById("tk-news").innerHTML = news.length
    ? news.map(n => {
        const href = safeHref(n.u);
        const title = href ? `<a href="${href}" target="_blank" rel="noopener noreferrer">${escHtml(n.t)}</a>` : escHtml(n.t);
        return `<div class="news-item"><div>${title}</div><div class="news-meta">${escHtml(n.src)} · ${escHtml(n.dt)} · <strong>${escHtml(n.sent)}</strong></div></div>`;
      }).join("")
    : '<div class="neu" style="font-size:12px">Chưa có tin tức riêng gắn mã này trong 14 ngày.</div>';
}

async function renderChart(){
  const tk = currentTicker;
  const statusEl = document.getElementById("shard-status");
  if (!tk) return;
  if (!plotlyReady("chart-price")) return;
  let s = null;
  try {
    const isInline = !!(DATA.series && DATA.series[tk]);
    if (!isInline){
      statusEl.style.display = "inline-block";
      statusEl.textContent = `Đang nạp shard data/s/${shardKey(tk)}.json...`;
    }
    s = await ensureSeries(tk);
    statusEl.style.display = "none";
  } catch (err) {
    statusEl.style.display = "inline-block";
    statusEl.textContent = `Lỗi nạp dữ liệu ${tk}`;
    document.getElementById("chart-price").innerHTML = `<div class="notice">Không nạp được shard <code>data/s/${shardKey(tk)}.json</code> (${escHtml(err.message)}). Nếu mở trực tiếp bằng file://, hãy chạy <code>python -m http.server</code> trong thư mục <code>site/</code>.</div>`;
    document.getElementById("chart-sub").innerHTML = "";
    document.getElementById("chart-macd").innerHTML = "";
    return;
  }
  if (!s){
    document.getElementById("chart-price").innerHTML = '<div class="notice">Không có chuỗi giá cho mã này.</div>';
    return;
  }
  const nBars = Number(document.getElementById("tk-range").value || 120);
  const start = Math.max(0, s.i.length - nBars);
  const sl = arr => arr.slice(start);
  const x = sl(s.i).map(idx => DATA.dates[idx]);
  const c = themeColors();
  const showMa = document.getElementById("chk-ma").checked;
  const showBb = document.getElementById("chk-bb").checked;

  const pTraces = [{
    type:"candlestick", name:tk, x,
    open:sl(s.o), high:sl(s.h), low:sl(s.l), close:sl(s.c),
    increasing:{line:{color:c.up}}, decreasing:{line:{color:c.down}}, yaxis:"y",
  },{
    type:"bar", name:"Khối lượng", x, y:sl(s.v),
    marker:{color:"rgba(100,116,139,0.28)"}, yaxis:"y2",
  }];
  if (showMa){
    pTraces.push(
      {type:"scatter",mode:"lines",name:"MA20",x,y:sl(s.m20),line:{color:"#2563eb",width:1.4}},
      {type:"scatter",mode:"lines",name:"MA50",x,y:sl(s.m50),line:{color:"#f59e0b",width:1.4}},
      {type:"scatter",mode:"lines",name:"MA200",x,y:sl(s.m200),line:{color:"#8b5cf6",width:1.4,dash:"dot"}},
    );
  }
  if (showBb){
    pTraces.push(
      {type:"scatter",mode:"lines",name:"BB Upper",x,y:sl(s.bu),line:{color:"#94a3b8",width:1,dash:"dash"}},
      {type:"scatter",mode:"lines",name:"BB Lower",x,y:sl(s.bl),line:{color:"#94a3b8",width:1,dash:"dash"},fill:"tonexty",fillcolor:"rgba(148,163,184,0.08)"},
    );
  }
  Plotly.react("chart-price", pTraces, {
    height:420, margin:{l:48,r:48,t:24,b:28}, hovermode:"x unified",
    paper_bgcolor:c.bg, plot_bgcolor:c.bg, font:{color:c.fg,size:11.5},
    legend:{orientation:"h",y:1.08},
    xaxis:{type:"category",nticks:10,rangeslider:{visible:false},gridcolor:c.grid},
    yaxis:{title:"Giá",gridcolor:c.grid,domain:[0.22,1]},
    yaxis2:{title:"KL",overlaying:"y",side:"right",showgrid:false,range:[0,Math.max(...sl(s.v).filter(Boolean),1)*3.6]},
  }, {responsive:true});

  Plotly.react("chart-sub", [
    {type:"scatter",mode:"lines",name:"RSI(14)",x,y:sl(s.r),line:{color:"#2563eb",width:1.6}},
    {type:"scatter",mode:"lines",name:"MFI(14)",x,y:sl(s.mf),line:{color:"#f59e0b",width:1.4}},
    {type:"scatter",mode:"lines",name:"ADX(14)",x,y:sl(s.ax),line:{color:"#8b5cf6",width:1.2,dash:"dot"}},
    {type:"bar",name:"CMF(20)",x,y:sl(s.cf),yaxis:"y2",marker:{color:sl(s.cf).map(v => (v||0)>=0 ? "rgba(5,150,105,0.45)" : "rgba(220,38,38,0.45)")}},
  ], {
    height:220, margin:{l:48,r:48,t:22,b:26}, hovermode:"x unified",
    paper_bgcolor:c.bg, plot_bgcolor:c.bg, font:{color:c.fg,size:11},
    legend:{orientation:"h",y:1.14},
    xaxis:{type:"category",nticks:10,gridcolor:c.grid},
    yaxis:{range:[0,100],gridcolor:c.grid,title:"RSI/MFI/ADX"},
    yaxis2:{overlaying:"y",side:"right",showgrid:false,range:[-0.5,0.5],title:"CMF"},
    shapes:[
      {type:"line",xref:"paper",x0:0,x1:1,y0:70,y1:70,line:{color:c.down,width:1,dash:"dot"}},
      {type:"line",xref:"paper",x0:0,x1:1,y0:30,y1:30,line:{color:c.up,width:1,dash:"dot"}},
    ],
  }, {responsive:true});

  Plotly.react("chart-macd", [
    {type:"bar",name:"Histogram",x,y:sl(s.mh),marker:{color:sl(s.mh).map(v => (v||0)>=0 ? c.up : c.down)}},
    {type:"scatter",mode:"lines",name:"MACD",x,y:sl(s.mc),line:{color:"#2563eb",width:1.5}},
    {type:"scatter",mode:"lines",name:"Signal",x,y:sl(s.ms),line:{color:"#f59e0b",width:1.4}},
  ], {
    height:170, margin:{l:48,r:48,t:20,b:26}, hovermode:"x unified",
    paper_bgcolor:c.bg, plot_bgcolor:c.bg, font:{color:c.fg,size:11},
    legend:{orientation:"h",y:1.18},
    xaxis:{type:"category",nticks:10,gridcolor:c.grid},
    yaxis:{gridcolor:c.grid,title:"MACD"},
  }, {responsive:true});
}

function renderSectorsTable(){
  document.getElementById("sec-tbody").innerHTML = DATA.sectors.map(s => `
    <tr>
      <td class="l"><strong>${escHtml(s.sector)}</strong></td>
      <td>${s.count}</td>
      <td class="${clsPct(s.pct_1d)}">${fmtPct(s.pct_1d)}</td>
      <td class="${clsPct(s.pct_20d)}">${fmtPct(s.pct_20d)}</td>
      <td>${fmtNum(s.above_ma20_pct,1)}%</td>
      <td>${fmtNum(s.avg_val_20d_sum,0)}</td>
      <td class="${clsPct(s.foreign_5d_sum)}">${fmtNum(s.foreign_5d_sum,1,true)}</td>
      <td><span class="${scoreClass(s.avg_composite)}">${fmtNum(s.avg_composite,1)}</span></td>
      <td>${fmtNum(s.avg_pe,1)}</td>
      <td>${fmtNum(s.avg_roe,1)}%</td>
      <td>${s.breakout_count}</td>
      <td class="l"><span class="tk-link" onclick="selectTicker('${escHtml(s.top_ticker)}',true)">${escHtml(s.top_ticker)}</span></td>
    </tr>`).join("");
}
function renderSectorChart(){
  if (!plotlyReady("chart-sector") || !DATA.sectors.length) return;
  const c = themeColors();
  const s = [...DATA.sectors].sort((a,b) => (a.avg_composite||0)-(b.avg_composite||0));
  Plotly.react("chart-sector", [{
    type:"bar", orientation:"h",
    y:s.map(x => x.sector), x:s.map(x => x.avg_composite||0),
    marker:{color:s.map(x => (x.avg_composite||0)>=55 ? c.up : ((x.avg_composite||0)>=45 ? "#2563eb" : c.down))},
    text:s.map(x => `${fmtNum(x.avg_composite,1)}đ · ${fmtPct(x.pct_20d,1)}`),
    textposition:"auto",
  }], {
    height:Math.max(320, s.length*26), margin:{l:160,r:30,t:16,b:34},
    paper_bgcolor:c.bg, plot_bgcolor:c.bg, font:{color:c.fg,size:11.5},
    xaxis:{title:"Điểm Composite TB",range:[0,100],gridcolor:c.grid},
  }, {responsive:true});
}
async function renderCompare(){
  if (!plotlyReady("chart-compare")) return;
  const raw = document.getElementById("cmp-input").value.trim();
  const list = (raw ? raw.split(",") : DATA.tickers.slice(0,4))
    .map(t => t.trim().toUpperCase()).filter(t => DATA.insights[t]).slice(0,4);
  if (!raw && list.length) document.getElementById("cmp-input").value = list.join(",");
  document.getElementById("cmp-status").textContent = "Đang nạp dữ liệu...";
  const traces = [];
  const palette = ["#2563eb","#059669","#f59e0b","#dc2626"];
  for (let idx = 0; idx < list.length; idx++){
    const tk = list[idx];
    try {
      const s = await ensureSeries(tk);
      if (!s || !s.c.length) continue;
      const start = Math.max(0, s.i.length - 120);
      const cls = s.c.slice(start);
      const base = cls.find(v => v && v > 0) || 1;
      traces.push({
        type:"scatter", mode:"lines", name:tk,
        x:s.i.slice(start).map(i => DATA.dates[i]),
        y:cls.map(v => v !== null ? +(v/base*100).toFixed(2) : null),
        line:{color:palette[idx%palette.length],width:2},
      });
    } catch(e){}
  }
  document.getElementById("cmp-status").textContent = traces.length ? `Đang so sánh: ${traces.map(t=>t.name).join(", ")}` : "Không nạp được mã nào";
  const c = themeColors();
  Plotly.react("chart-compare", traces, {
    height:360, margin:{l:48,r:24,t:24,b:34}, hovermode:"x unified",
    paper_bgcolor:c.bg, plot_bgcolor:c.bg, font:{color:c.fg,size:11.5},
    legend:{orientation:"h",y:1.09},
    xaxis:{type:"category",nticks:10,gridcolor:c.grid},
    yaxis:{title:"Chỉ số gốc 100",gridcolor:c.grid},
  }, {responsive:true});
}

function setPreset(p){
  activePreset = p;
  document.querySelectorAll("#preset-bar .btn").forEach(b => b.classList.toggle("active", b.dataset.preset === p));
  scrPage = 1;
  renderScreener();
}
function resetPageAndRenderScreener(){ scrPage = 1; renderScreener(); }
function getFilteredRows(){
  const q = (document.getElementById("scr-q").value || "").trim().toLowerCase();
  const ex = document.getElementById("scr-ex").value;
  const sec = document.getElementById("scr-sec").value;
  const liq = Number(document.getElementById("scr-liq").value || 0);
  const rows = DATA.tickers.map(t => DATA.insights[t]).filter(r => {
    if (ex && r.exchange !== ex) return false;
    if (sec && r.sector !== sec) return false;
    if (liq > 0 && (r.avg_val_20d === null || r.avg_val_20d < liq)) return false;
    if (q && !(r.ticker.toLowerCase().includes(q) || (r.company_name||"").toLowerCase().includes(q) || (r.sector||"").toLowerCase().includes(q))) return false;
    if (activePreset === "top_comp" && (r.composite_score || 0) < 70) return false;
    if (activePreset === "breakout" && !(r.patterns || []).includes("Breakout KL")) return false;
    if (activePreset === "oversold" && (r.rsi === null || r.rsi > 30)) return false;
    if (activePreset === "value" && !(r.pe !== null && r.pe > 0 && r.pe < 12 && r.roe !== null && r.roe > 15)) return false;
    if (activePreset === "foreign_buy" && !(r.foreign_net_5d_bn !== null && r.foreign_net_5d_bn > 0)) return false;
    if (activePreset === "prop_buy" && !(r.prop_net_5d_bn !== null && r.prop_net_5d_bn > 0)) return false;
    return true;
  });
  rows.sort((a,b) => {
    const va = a[sortKey], vb = b[sortKey];
    if (va === null || va === undefined) return 1;
    if (vb === null || vb === undefined) return -1;
    if (typeof va === "string") return va.localeCompare(String(vb)) * sortDir;
    return (va - vb) * sortDir;
  });
  return rows;
}
function renderPager(elId, total, page, pageSize, onPageJs){
  const totalPages = Math.max(1, Math.ceil(total / pageSize));
  const cur = Math.min(Math.max(1, page), totalPages);
  const start = total ? (cur - 1) * pageSize + 1 : 0;
  const end = Math.min(total, cur * pageSize);
  document.getElementById(elId).innerHTML = `
    <span>Hiển thị <strong>${start}–${end}</strong> / <strong>${total}</strong> mã (trang ${cur}/${totalPages})</span>
    <div class="pager-btns">
      <button class="btn" ${cur<=1?"disabled":""} onclick="${onPageJs}(1)">«</button>
      <button class="btn" ${cur<=1?"disabled":""} onclick="${onPageJs}(${cur-1})">‹</button>
      <button class="btn" ${cur>=totalPages?"disabled":""} onclick="${onPageJs}(${cur+1})">›</button>
      <button class="btn" ${cur>=totalPages?"disabled":""} onclick="${onPageJs}(${totalPages})">»</button>
    </div>`;
}
function goScrPage(p){ scrPage = p; renderScreener(); }
function renderScreener(){
  const rows = getFilteredRows();
  const totalPages = Math.max(1, Math.ceil(rows.length / scrPageSize));
  scrPage = Math.min(Math.max(1, scrPage), totalPages);
  const slice = rows.slice((scrPage - 1) * scrPageSize, scrPage * scrPageSize);
  document.getElementById("scr-tbody").innerHTML = slice.length
    ? slice.map(r => `
      <tr>
        <td class="l"><span class="tk-link" onclick="selectTicker('${escHtml(r.ticker)}',true)">${escHtml(r.ticker)}</span></td>
        <td class="l">${escHtml(r.exchange)}</td>
        <td class="l">${escHtml(r.sector)}</td>
        <td>${fmtNum(r.close,2)}</td>
        <td class="${clsPct(r.pct_1d)}">${fmtPct(r.pct_1d)}</td>
        <td class="${clsPct(r.pct_20d)}">${fmtPct(r.pct_20d,1)}</td>
        <td>${fmtNum(r.avg_val_20d,1)}</td>
        <td>${fmtNum(r.vol_ratio,2)}x</td>
        <td>${fmtNum(r.rsi,1)}</td>
        <td class="${clsPct(r.cmf)}">${fmtNum(r.cmf,3,true)}</td>
        <td>${fmtNum(r.pe,1)}</td>
        <td>${fmtNum(r.roe,1)}</td>
        <td class="${clsPct(r.foreign_net_5d_bn)}">${fmtNum(r.foreign_net_5d_bn,1,true)}</td>
        <td>${r.quant_score}</td>
        <td><strong>${r.composite_score}</strong></td>
        <td class="l"><span class="${scoreClass(r.composite_score)}">${escHtml(r.composite_badge)}</span></td>
        <td class="l neu">${escHtml(r.pat_str || "—")}</td>
      </tr>`).join("")
    : '<tr><td colspan="17" style="text-align:center;color:var(--muted)">Không có mã nào khớp bộ lọc.</td></tr>';
  renderPager("scr-pager", rows.length, scrPage, scrPageSize, "goScrPage");
}
function exportCsv(){
  const rows = getFilteredRows();
  const cols = ["ticker","exchange","sector","date","close","pct_1d","pct_5d","pct_20d","avg_val_20d","vol_ratio","rsi","mfi","cmf","adx","rs_20d","pe","pb","roe","roa","market_cap","foreign_net_bn","foreign_net_5d_bn","prop_net_5d_bn","quant_score","fund_score","inst_score","composite_score","composite_badge","pat_str"];
  const esc = v => '"' + String(v ?? "").replace(/"/g,'""') + '"';
  const csv = "\uFEFF" + [cols.join(",")].concat(rows.map(r => cols.map(k => esc(r[k])).join(","))).join("\n");
  const blob = new Blob([csv], {type:"text/csv;charset=utf-8;"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `quantpulse_v4_${DATA.latest_date}.csv`;
  a.click();
}

function goFundPage(p){ fundPage = p; renderFundamentals(); }
function renderFundamentals(){
  const ex = document.getElementById("fund-ex").value;
  const sec = document.getElementById("fund-sec").value;
  const liq = Number(document.getElementById("fund-liq").value || 0);
  const rows = DATA.tickers.map(t => DATA.insights[t]).filter(r => {
    if (ex && r.exchange !== ex) return false;
    if (sec && r.sector !== sec) return false;
    if (liq > 0 && (r.avg_val_20d === null || r.avg_val_20d < liq)) return false;
    return r.pe !== null || r.pb !== null || r.roe !== null;
  });
  const med = arr => {
    const a = arr.filter(v => v !== null && Number.isFinite(v)).sort((x,y)=>x-y);
    if (!a.length) return null;
    const m = Math.floor(a.length/2);
    return a.length%2 ? a[m] : (a[m-1]+a[m])/2;
  };
  const peValid = rows.filter(r => r.pe !== null && r.pe > 0 && r.pe <= 60).map(r => r.pe);
  const pbValid = rows.filter(r => r.pb !== null && r.pb > 0 && r.pb <= 20).map(r => r.pb);
  const roeValid = rows.filter(r => r.roe !== null && r.roe > -50 && r.roe <= 100).map(r => r.roe);
  const cheapCount = rows.filter(r => r.pe > 0 && r.pe < 12 && r.roe > 15).length;
  document.getElementById("fund-kpis").innerHTML = [
    {k:"Số mã có BCTC (đã lọc)", v:`${rows.length} mã`, s:"P/E, P/B hoặc ROE hợp lệ"},
    {k:"P/E trung vị", v:fmtNum(med(peValid),2), s:"Lọc 0 &lt; P/E ≤ 60"},
    {k:"P/B trung vị", v:fmtNum(med(pbValid),2), s:"Lọc 0 &lt; P/B ≤ 20"},
    {k:"ROE trung vị", v:fmtNum(med(roeValid),1)+"%", s:`P/E&lt;12 &amp; ROE&gt;15%: <strong>${cheapCount} mã</strong>`},
  ].map(c => `<div class="kpi"><div class="k">${c.k}</div><div class="v">${c.v}</div><div class="s">${c.s}</div></div>`).join("");

  if (plotlyReady("chart-pe-roe")){
    const pts = rows.filter(r => r.pe !== null && r.roe !== null && r.pe > 0 && r.pe <= 50 && r.roe >= -20 && r.roe <= 80);
    const c = themeColors();
    Plotly.react("chart-pe-roe", [{
      type:"scatter", mode:"markers+text",
      x:pts.map(r => r.pe), y:pts.map(r => r.roe),
      text:pts.slice().sort((a,b)=>(b.avg_val_20d||0)-(a.avg_val_20d||0)).length > 45 ? pts.map(r => (r.avg_val_20d||0)>=80 ? r.ticker : "") : pts.map(r => r.ticker),
      textposition:"top center", textfont:{size:10},
      customdata:pts.map(r => [r.ticker, r.sector, r.pb, r.composite_score, r.avg_val_20d]),
      hovertemplate:"<b>%{customdata[0]}</b> (%{customdata[1]})<br>P/E: %{x:.2f} | ROE: %{y:.1f}%<br>P/B: %{customdata[2]} | Composite: %{customdata[3]}<br>GTGD 20P: %{customdata[4]} tỷ<extra></extra>",
      marker:{
        size:pts.map(r => Math.max(7, Math.min(24, 6 + Math.sqrt(Math.max(0, r.avg_val_20d||0))))),
        color:pts.map(r => r.composite_score || 50),
        colorscale:"RdYlGn", cmin:25, cmax:80, showscale:true,
        colorbar:{title:"Composite"}, opacity:0.82, line:{width:0.8,color:"#fff"},
      },
    }], {
      height:400, margin:{l:52,r:24,t:20,b:44},
      paper_bgcolor:c.bg, plot_bgcolor:c.bg, font:{color:c.fg,size:11.5},
      xaxis:{title:"P/E (lần)",gridcolor:c.grid,range:[0,Math.min(50,Math.max(20,...pts.map(p=>p.pe))+2)]},
      yaxis:{title:"ROE (%)",gridcolor:c.grid},
      shapes:[
        {type:"line",x0:12,x1:12,y0:-20,y1:80,line:{color:c.up,width:1,dash:"dash"}},
        {type:"line",x0:0,x1:50,y0:15,y1:15,line:{color:c.up,width:1,dash:"dash"}},
      ],
    }, {responsive:true});
    const el = document.getElementById("chart-pe-roe");
    if (!el._boundClick){
      el.on("plotly_click", ev => {
        const tk = ev && ev.points && ev.points[0] && ev.points[0].customdata && ev.points[0].customdata[0];
        if (tk) selectTicker(tk, true);
      });
      el._boundClick = true;
    }
  }

  const sorted = [...rows].sort((a,b) => (b.fund_score ?? -1) - (a.fund_score ?? -1) || (b.roe ?? -999) - (a.roe ?? -999));
  const totalPages = Math.max(1, Math.ceil(sorted.length / fundPageSize));
  fundPage = Math.min(Math.max(1, fundPage), totalPages);
  const slice = sorted.slice((fundPage-1)*fundPageSize, fundPage*fundPageSize);
  document.getElementById("fund-tbody").innerHTML = slice.map(r => `
    <tr>
      <td class="l"><span class="tk-link" onclick="selectTicker('${escHtml(r.ticker)}',true)">${escHtml(r.ticker)}</span></td>
      <td class="l">${escHtml(r.exchange)}</td>
      <td class="l">${escHtml(r.sector)}</td>
      <td>${fmtNum(r.close,2)}</td>
      <td>${fmtNum(r.market_cap,0)}</td>
      <td>${fmtNum(r.pe,2)}</td>
      <td>${fmtNum(r.pb,2)}</td>
      <td>${fmtNum(r.eps,0)}</td>
      <td class="${clsPct(r.roe)}">${fmtNum(r.roe,1)}</td>
      <td>${fmtNum(r.roa,1)}</td>
      <td class="${clsPct(r.profit_growth_yoy)}">${fmtNum(r.profit_growth_yoy,1)}</td>
      <td>${fmtNum(r.debt_to_equity,2)}</td>
      <td>${fmtNum(r.dividend_yield,2)}</td>
      <td>${fmtNum(r.fund_score,1)}</td>
      <td><strong>${r.composite_score}</strong></td>
    </tr>`).join("") || '<tr><td colspan="15" style="text-align:center;color:var(--muted)">Không có dữ liệu BCTC khớp bộ lọc.</td></tr>';
  renderPager("fund-pager", sorted.length, fundPage, fundPageSize, "goFundPage");
}

function renderFlowTab(){
  if (plotlyReady("chart-flow") && DATA.breadth.length){
    const c = themeColors();
    const x = DATA.breadth.map(b => b.d);
    Plotly.react("chart-flow", [
      {type:"bar", name:"Khối ngoại ròng (tỷ)", x, y:DATA.breadth.map(b => b.f_net), marker:{color:DATA.breadth.map(b => (b.f_net||0)>=0 ? c.up : c.down)}},
      {type:"scatter", mode:"lines+markers", name:"Tự doanh ròng (tỷ)", x, y:DATA.breadth.map(b => b.p_net), line:{color:"#f59e0b",width:2}},
    ], {
      height:330, margin:{l:52,r:24,t:24,b:34}, hovermode:"x unified",
      paper_bgcolor:c.bg, plot_bgcolor:c.bg, font:{color:c.fg,size:11.5},
      legend:{orientation:"h",y:1.09}, xaxis:{type:"category",nticks:10,gridcolor:c.grid}, yaxis:{title:"Tỷ VND",gridcolor:c.grid},
    }, {responsive:true});
  }
  const all = DATA.tickers.map(t => DATA.insights[t]);
  const fBuy = all.filter(r => r.foreign_net_5d_bn !== null && r.foreign_net_5d_bn > 0).sort((a,b) => b.foreign_net_5d_bn - a.foreign_net_5d_bn).slice(0,20);
  const fSell = all.filter(r => r.foreign_net_5d_bn !== null && r.foreign_net_5d_bn < 0).sort((a,b) => a.foreign_net_5d_bn - b.foreign_net_5d_bn).slice(0,20);
  const pBuy = all.filter(r => r.prop_net_5d_bn !== null && r.prop_net_5d_bn > 0).sort((a,b) => b.prop_net_5d_bn - a.prop_net_5d_bn).slice(0,20);
  const pSell = all.filter(r => r.prop_net_5d_bn !== null && r.prop_net_5d_bn < 0).sort((a,b) => a.prop_net_5d_bn - b.prop_net_5d_bn).slice(0,20);
  const fRow = r => `<tr><td class="l"><span class="tk-link" onclick="selectTicker('${escHtml(r.ticker)}',true)">${escHtml(r.ticker)}</span></td><td class="l">${escHtml(r.exchange)}</td><td class="${clsPct(r.foreign_net_bn)}">${fmtNum(r.foreign_net_bn,1,true)}</td><td class="${clsPct(r.foreign_net_5d_bn)}"><strong>${fmtNum(r.foreign_net_5d_bn,1,true)}</strong></td><td class="${clsPct(r.foreign_net_20d_bn)}">${fmtNum(r.foreign_net_20d_bn,1,true)}</td><td class="${clsPct(r.pct_1d)}">${fmtPct(r.pct_1d)}</td><td>${r.composite_score}</td></tr>`;
  const pRow = r => `<tr><td class="l"><span class="tk-link" onclick="selectTicker('${escHtml(r.ticker)}',true)">${escHtml(r.ticker)}</span></td><td class="l">${escHtml(r.exchange)}</td><td class="${clsPct(r.prop_net_bn)}">${fmtNum(r.prop_net_bn,1,true)}</td><td class="${clsPct(r.prop_net_5d_bn)}"><strong>${fmtNum(r.prop_net_5d_bn,1,true)}</strong></td><td class="${clsPct(r.foreign_net_5d_bn)}">${fmtNum(r.foreign_net_5d_bn,1,true)}</td><td>${r.composite_score}</td></tr>`;
  document.getElementById("fl-buy-tbody").innerHTML = fBuy.map(fRow).join("") || '<tr><td colspan="7" style="text-align:center;color:var(--muted)">Chưa có dữ liệu khối ngoại.</td></tr>';
  document.getElementById("fl-sell-tbody").innerHTML = fSell.map(fRow).join("") || '<tr><td colspan="7" style="text-align:center;color:var(--muted)">Chưa có dữ liệu khối ngoại.</td></tr>';
  document.getElementById("pr-buy-tbody").innerHTML = pBuy.map(pRow).join("") || '<tr><td colspan="6" style="text-align:center;color:var(--muted)">Chưa có dữ liệu tự doanh mua ròng.</td></tr>';
  document.getElementById("pr-sell-tbody").innerHTML = pSell.map(pRow).join("") || '<tr><td colspan="6" style="text-align:center;color:var(--muted)">Chưa có dữ liệu tự doanh bán ròng.</td></tr>';
}

function renderVerifyTables(){
  document.getElementById("bt-tbody").innerHTML = DATA.backtest.length
    ? DATA.backtest.map(b => `<tr>
        <td class="l"><strong>${escHtml(b.bucket)}</strong></td>
        <td>${b.n5}</td><td class="${clsPct(b.r5)}">${fmtPct(b.r5,2)}</td><td>${b.w5 !== null ? b.w5+"%" : "—"}</td>
        <td>${b.n10}</td><td class="${clsPct(b.r10)}">${fmtPct(b.r10,2)}</td><td>${b.w10 !== null ? b.w10+"%" : "—"}</td>
        <td>${b.n20}</td><td class="${clsPct(b.r20)}">${fmtPct(b.r20,2)}</td><td>${b.w20 !== null ? b.w20+"%" : "—"}</td>
      </tr>`).join("")
    : '<tr><td colspan="10" style="text-align:center;color:var(--muted)">Chưa đủ dữ liệu lịch sử để kiểm chứng.</td></tr>';
  const h = DATA.health || {};
  const srcText = Object.entries(h.sources || {}).map(([k,v]) => `${k}: ${v}`).join(" · ") || "—";
  document.getElementById("health-grid").innerHTML = `
    <div class="lv"><div class="k">Tổng số mã</div><div class="v">${h.total_tickers||0} mã</div></div>
    <div class="lv"><div class="k">HOSE / HNX / UPCOM</div><div class="v">${h.hose_count||0} / ${h.hnx_count||0} / ${h.upcom_count||0}</div></div>
    <div class="lv"><div class="k">Nhúng sẵn / JSON Shards</div><div class="v">${h.inline_charts||0} mã / ${h.shard_count||0} tệp</div></div>
    <div class="lv"><div class="k">Số phiên trung vị</div><div class="v">${h.median_sessions||0} phiên</div></div>
    <div class="lv"><div class="k">Mã có BCTC / Flow</div><div class="v">${h.fund_count||0} / ${h.flow_count||0}</div></div>
    <div class="lv"><div class="k">Nguồn giá</div><div class="v" style="font-size:12px">${escHtml(srcText)}</div></div>
    <div class="lv"><div class="k">Kho tin 14 ngày</div><div class="v">${h.total_news||0} bài</div></div>`;
  const mnews = (DATA.news && DATA.news.MARKET) || [];
  document.getElementById("market-news-list").innerHTML = mnews.length
    ? mnews.map(n => {
        const href = safeHref(n.u);
        const title = href ? `<a href="${href}" target="_blank" rel="noopener noreferrer"><strong>${escHtml(n.t)}</strong></a>` : `<strong>${escHtml(n.t)}</strong>`;
        return `<div class="news-item"><div>${title}</div>${n.s?`<div style="font-size:12px;color:var(--muted)">${escHtml(n.s)}</div>`:""}<div class="news-meta">${escHtml(n.src)} · ${escHtml(n.dt)} · ${escHtml(n.sent)}</div></div>`;
      }).join("")
    : '<div class="neu">Chưa có tin thị trường.</div>';
}
function renderBreadthChart(){
  if (!plotlyReady("chart-breadth") || !DATA.breadth.length) return;
  const c = themeColors();
  const x = DATA.breadth.map(b => b.d);
  Plotly.react("chart-breadth", [
    {type:"scatter",mode:"lines",name:"% > MA20",x,y:DATA.breadth.map(b=>b.b20),line:{color:"#2563eb",width:2}},
    {type:"scatter",mode:"lines",name:"% > MA50",x,y:DATA.breadth.map(b=>b.b50),line:{color:c.up,width:1.6}},
    {type:"scatter",mode:"lines",name:"VN-INDEX",x,y:DATA.breadth.map(b=>b.vni),line:{color:"#f59e0b",width:1.8,dash:"dot"},yaxis:"y2"},
  ], {
    height:360, margin:{l:48,r:56,t:24,b:34}, hovermode:"x unified",
    paper_bgcolor:c.bg, plot_bgcolor:c.bg, font:{color:c.fg,size:11.5},
    legend:{orientation:"h",y:1.09}, xaxis:{type:"category",nticks:10,gridcolor:c.grid},
    yaxis:{title:"% mã",range:[0,100],gridcolor:c.grid},
    yaxis2:{title:"VN-INDEX",overlaying:"y",side:"right",showgrid:false},
  }, {responsive:true});
}

function toggleTheme(){
  const root = document.documentElement;
  const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
  root.setAttribute("data-theme", next);
  try { localStorage.setItem("qp_theme", next); } catch(e){}
  document.getElementById("theme-toggle").textContent = next === "dark" ? "☀️ Sáng" : "🌙 Tối";
  const active = document.querySelector(".panel.active");
  if (!active) return;
  if (active.id === "panel-stock") renderChart();
  if (active.id === "panel-sectors") { renderSectorChart(); renderCompare(); }
  if (active.id === "panel-fundamentals") renderFundamentals();
  if (active.id === "panel-flow") renderFlowTab();
  if (active.id === "panel-verify") renderBreadthChart();
}

document.addEventListener("DOMContentLoaded", () => {
  try {
    if (localStorage.getItem("qp_theme") === "dark"){
      document.documentElement.setAttribute("data-theme","dark");
      document.getElementById("theme-toggle").textContent = "☀️ Sáng";
    }
  } catch(e){}
  document.querySelectorAll("#main-tabs .tab").forEach(btn => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
  document.querySelectorAll("#scr-thead th[data-k]").forEach(th => {
    th.addEventListener("click", () => {
      const k = th.dataset.k;
      if (sortKey === k) sortDir *= -1;
      else { sortKey = k; sortDir = (k === "ticker" || k === "sector" || k === "exchange" || k === "composite_badge") ? 1 : -1; }
      scrPage = 1;
      renderScreener();
    });
  });
  renderHeaderAndKpis();
  populateSelects();
  renderSectorsTable();
  renderVerifyTables();
  const hash = location.hash.replace("#","").toUpperCase();
  const initTk = DATA.insights[hash] ? hash : currentTicker;
  selectTicker(initTk, false);
  renderScreener();
  window.addEventListener("load", () => renderChart());
});
</script>
</body>
</html>
"""


def build_page(payload: dict) -> str:
    replacements = {
        "__VERSION__": str(payload["version"]),
        "__UPDATED__": str(payload["updated"]),
        "__PLOTLY_CDN__": PLOTLY_CDN,
        "__PAYLOAD_JSON__": _safe_json_for_script(payload),
    }
    pattern = re.compile("|".join(re.escape(k) for k in replacements))
    return pattern.sub(lambda m: replacements[m.group(0)], PAGE_TEMPLATE)


def export_csv(payload: dict, out_path: str):
    cols = [
        "ticker", "exchange", "company_name", "sector", "date", "close", "volume",
        "avg_val_20d", "pct_1d", "pct_5d", "pct_20d", "pct_60d", "rs_20d", "rs_60d",
        "vol_ratio", "pct_from_52w", "rsi", "mfi", "cmf", "adx", "atr_pct",
        "support_20d", "resistance_20d", "stop_loss_atr", "target_atr", "rr_ratio",
        "pe", "pb", "eps", "roe", "roa", "market_cap", "rev_growth_yoy",
        "profit_growth_yoy", "debt_to_equity", "dividend_yield",
        "foreign_net_bn", "foreign_net_5d_bn", "foreign_net_20d_bn", "foreign_room_pct",
        "prop_net_bn", "prop_net_5d_bn",
        "s_trend", "s_mom", "s_flow", "s_rs", "quant_score", "fund_score",
        "inst_score", "composite_score", "signal", "composite_badge", "patterns", "insight",
    ]
    rows = []
    for t in payload["tickers"]:
        r = dict(payload["insights"][t])
        r["patterns"] = ", ".join(r.get("patterns") or [])
        rows.append({c: r.get(c) for c in cols})
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8-sig")


def build_obsidian_daily_md(payload: dict) -> str:
    """Xuất báo cáo ngày YAML frontmatter chuẩn cho Obsidian Dataview."""
    vni = (payload.get("bench") or {}).get("VNINDEX") or {}
    b_last = payload["breadth"][-1] if payload.get("breadth") else {}
    all_rows = [payload["insights"][t] for t in payload["tickers"]]
    top_n = all_rows[:OBSIDIAN_TOP_N]
    breakouts = [r for r in all_rows if "Breakout KL" in (r.get("patterns") or [])]
    oversold = [r for r in all_rows if r.get("rsi") is not None and r["rsi"] <= 30]
    f_buy = sorted(
        [r for r in all_rows if (r.get("foreign_net_5d_bn") or 0) > 0],
        key=lambda x: x["foreign_net_5d_bn"],
        reverse=True,
    )[:10]
    mkt_news = ((payload.get("news") or {}).get("MARKET") or [])[:8]
    top1 = all_rows[0]["ticker"] if all_rows else ""

    lines = [
        "---",
        f"date: {_yaml_scalar(payload['latest_date'])}",
        "type: daily-market-report",
        f"version: {_yaml_scalar(payload['version'])}",
        f"vni_close: {_yaml_scalar(vni.get('close'))}",
        f"vni_pct_1d: {_yaml_scalar(vni.get('pct_1d'))}",
        f"breadth_ma20_pct: {_yaml_scalar(b_last.get('b20'))}",
        f"breadth_ma50_pct: {_yaml_scalar(b_last.get('b50'))}",
        f"total_tickers: {_yaml_scalar((payload.get('health') or {}).get('total_tickers', len(all_rows)))}",
        f"hose_count: {_yaml_scalar((payload.get('health') or {}).get('hose_count', 0))}",
        f"hnx_count: {_yaml_scalar((payload.get('health') or {}).get('hnx_count', 0))}",
        f"upcom_count: {_yaml_scalar((payload.get('health') or {}).get('upcom_count', 0))}",
        f"foreign_net_total_bn: {_yaml_scalar(b_last.get('f_net'))}",
        f"prop_net_total_bn: {_yaml_scalar(b_last.get('p_net'))}",
        f"breakout_count: {len(breakouts)}",
        f"oversold_count: {len(oversold)}",
        f"regime_label: {_yaml_scalar(b_last.get('regime', 'N/A'))}",
        f"top_ticker: {_yaml_scalar(top1)}",
        "tags: [chung-khoan, quantpulse, vietnam]",
        "---",
        "",
        f"# QuantPulse VN {payload['version']} — Báo cáo ngày {payload['latest_date']}",
        "",
        f"- **Cập nhật:** {payload['updated']} (giờ VN)",
        f"- **VN-INDEX:** {vni.get('close', '—')} ({vni.get('pct_1d', '—')}%)",
        f"- **Chế độ:** **{b_last.get('regime', '—')}** | Độ rộng `>MA20`: **{b_last.get('b20', '—')}%** | `>MA50`: **{b_last.get('b50', '—')}%**",
        f"- **Khối ngoại ròng:** {b_last.get('f_net', '—')} tỷ | **Tự doanh ròng:** {b_last.get('p_net', '—')} tỷ",
        f"- **Tín hiệu:** Tích cực {b_last.get('bull', 0)} · Tiêu cực {b_last.get('bear', 0)} · Breakout KL {len(breakouts)} · Quá bán RSI {len(oversold)}",
        "",
        f"## 1. Top {len(top_n)} Cổ phiếu Điểm Composite cao nhất",
        "",
        "| Mã | Sàn | Ngành | Giá | 1P% | GTGD 20P | P/E | ROE% | Ngoại 5P | Composite | Nhãn |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in top_n:
        p1 = f"{r['pct_1d']:+.2f}%" if r["pct_1d"] is not None else "—"
        fn5 = f"{r['foreign_net_5d_bn']:+.1f}" if r["foreign_net_5d_bn"] is not None else "—"
        pe_s = f"{r['pe']:.1f}" if r["pe"] is not None else "—"
        roe_s = f"{r['roe']:.1f}" if r["roe"] is not None else "—"
        liq_s = f"{r['avg_val_20d']:.1f}" if r["avg_val_20d"] is not None else "—"
        lines.append(
            f"| [[{r['ticker']}]] | {r['exchange']} | {r['sector']} | {r['close']} | {p1} | "
            f"{liq_s} | {pe_s} | {roe_s} | {fn5} | **{r['composite_score']}** | {r['composite_badge']} |"
        )

    lines += ["", "## 2. Ngoại gom ròng mạnh nhất (5 phiên)", ""]
    if f_buy:
        lines.append(", ".join(f"[[{r['ticker']}]] ({r['foreign_net_5d_bn']:+.1f} tỷ)" for r in f_buy))
    else:
        lines.append("Chưa có dữ liệu khối ngoại 5 phiên.")

    lines += ["", "## 3. Breakout KL & Quá bán RSI (≤30)", ""]
    lines.append(
        "**Breakout KL:** "
        + (", ".join(f"[[{r['ticker']}]] ({r['composite_score']}đ)" for r in breakouts[:15]) or "Không có.")
    )
    lines.append(
        "**Quá bán RSI ≤30:** "
        + (", ".join(f"[[{r['ticker']}]] (RSI {r['rsi']:.1f})" for r in sorted(oversold, key=lambda x: x["rsi"])[:15]) or "Không có.")
    )

    if mkt_news:
        lines += ["", "## 4. Tin thị trường nổi bật", ""]
        for n in mkt_news:
            u = _safe_url(n.get("u"))
            title = n.get("t", "")
            item = f"[{title}]({u})" if u else title
            lines.append(f"- {item} *({n.get('src', '')} · {n.get('sent', '')})*")
    return "\n".join(lines) + "\n"


def build_obsidian_markdown(payload: dict) -> str:
    """Alias giữ tương thích ngược."""
    return build_obsidian_daily_md(payload)


def _extract_user_notes(md_path: str) -> str:
    if not os.path.exists(md_path):
        return ""
    try:
        with open(md_path, "r", encoding="utf-8") as f:
            txt = f.read()
        if USER_NOTES_START in txt and USER_NOTES_END in txt:
            s = txt.index(USER_NOTES_START) + len(USER_NOTES_START)
            e = txt.index(USER_NOTES_END, s)
            return txt[s:e].strip("\n")
    except OSError:
        return ""
    return ""


def build_obsidian_ticker_md(r: dict, ticker_news: list, latest_date: str, existing_notes: str = "") -> str:
    """Tạo ghi chú cổ phiếu chuẩn YAML frontmatter cho Obsidian Dataview + giữ nguyên ghi chú tay."""
    tk = str(r["ticker"])
    patterns_str = ", ".join(r.get("patterns") or [])
    notes_body = existing_notes.strip() if existing_notes else "_Viết luận điểm đầu tư, vùng giải ngân và cảnh báo cá nhân của bạn tại đây._"

    lines = [
        "---",
        f"ticker: {_yaml_scalar(tk)}",
        "type: stock-note",
        f"date: {_yaml_scalar(r.get('date') or latest_date)}",
        f"exchange: {_yaml_scalar(r.get('exchange'))}",
        f"sector: {_yaml_scalar(r.get('sector'))}",
        f"company_name: {_yaml_scalar(r.get('company_name'))}",
        f"close: {_yaml_scalar(r.get('close'))}",
        f"pct_1d: {_yaml_scalar(r.get('pct_1d'))}",
        f"pct_5d: {_yaml_scalar(r.get('pct_5d'))}",
        f"pct_20d: {_yaml_scalar(r.get('pct_20d'))}",
        f"avg_val_20d: {_yaml_scalar(r.get('avg_val_20d'))}",
        f"vol_ratio: {_yaml_scalar(r.get('vol_ratio'))}",
        f"rsi_14: {_yaml_scalar(r.get('rsi'))}",
        f"mfi_14: {_yaml_scalar(r.get('mfi'))}",
        f"cmf_20: {_yaml_scalar(r.get('cmf'))}",
        f"adx_14: {_yaml_scalar(r.get('adx'))}",
        f"rs_20d: {_yaml_scalar(r.get('rs_20d'))}",
        f"pe: {_yaml_scalar(r.get('pe'))}",
        f"pb: {_yaml_scalar(r.get('pb'))}",
        f"eps: {_yaml_scalar(r.get('eps'))}",
        f"roe: {_yaml_scalar(r.get('roe'))}",
        f"roa: {_yaml_scalar(r.get('roa'))}",
        f"market_cap: {_yaml_scalar(r.get('market_cap'))}",
        f"dividend_yield: {_yaml_scalar(r.get('dividend_yield'))}",
        f"foreign_net_bn: {_yaml_scalar(r.get('foreign_net_bn'))}",
        f"foreign_net_5d_bn: {_yaml_scalar(r.get('foreign_net_5d_bn'))}",
        f"foreign_net_20d_bn: {_yaml_scalar(r.get('foreign_net_20d_bn'))}",
        f"prop_net_bn: {_yaml_scalar(r.get('prop_net_bn'))}",
        f"prop_net_5d_bn: {_yaml_scalar(r.get('prop_net_5d_bn'))}",
        f"quant_score: {_yaml_scalar(r.get('quant_score'))}",
        f"fundamental_score: {_yaml_scalar(r.get('fund_score'))}",
        f"inst_flow_score: {_yaml_scalar(r.get('inst_score'))}",
        f"composite_score: {_yaml_scalar(r.get('composite_score'))}",
        f"composite_badge: {_yaml_scalar(r.get('composite_badge'))}",
        f"patterns: {_yaml_scalar(patterns_str)}",
        f"tags: [chung-khoan, quantpulse, {tk.lower()}]",
        "---",
        "",
        f"# {tk} — {r.get('company_name') or r.get('sector')}",
        "",
        f"> Liên kết báo cáo ngày: [[{latest_date}]] | Sàn: **{r.get('exchange')}** | Ngành: **{r.get('sector')}**",
        "",
        "## Nhận định tự động",
        "",
        r.get("insight") or "Chưa có nhận định chi tiết.",
        "",
        "## Chỉ số nổi bật",
        "",
        f"- **Giá đóng cửa:** {r.get('close')} ({r.get('pct_1d')}% 1P · {r.get('pct_20d')}% 20P) | **GTGD TB 20P:** {r.get('avg_val_20d')} tỷ",
        f"- **Điểm số:** Composite **{r.get('composite_score')}** ({r.get('composite_badge')}) — KT {r.get('quant_score')} · CB {r.get('fund_score')} · Tổ chức {r.get('inst_score')}",
        f"- **Kế hoạch ATR:** Hỗ trợ 20P {r.get('support_20d')} · Kháng cự 20P {r.get('resistance_20d')} · Cắt lỗ {r.get('stop_loss_atr')} · Mục tiêu {r.get('target_atr')} (R:R {r.get('rr_ratio')})",
        f"- **Cơ bản:** P/E {r.get('pe')} · P/B {r.get('pb')} · ROE {r.get('roe')}% · EPS {r.get('eps')} · Vốn hóa {r.get('market_cap')} tỷ",
        f"- **Tổ chức:** Ngoại 1P {r.get('foreign_net_bn')} tỷ · 5P {r.get('foreign_net_5d_bn')} tỷ · 20P {r.get('foreign_net_20d_bn')} tỷ | Tự doanh 5P {r.get('prop_net_5d_bn')} tỷ",
        f"- **Mẫu hình:** {patterns_str or 'Không có'}",
        "",
    ]

    if ticker_news:
        lines += ["## Tin tức gần đây", ""]
        for n in ticker_news[:5]:
            u = _safe_url(n.get("u"))
            t = n.get("t", "")
            lines.append(f"- {f'[{t}]({u})' if u else t} *({n.get('src', '')} · {n.get('dt', '')} · {n.get('sent', '')})*")
        lines.append("")

    lines += [
        "## Ghi chú cá nhân",
        USER_NOTES_START,
        notes_body,
        USER_NOTES_END,
        "",
    ]
    return "\n".join(lines)


def write_outputs(
    payload: dict,
    shards: dict,
    site_dir: str = "site",
    vault_dir: str = "obsidian_vault",
    obsidian_ticker_limit: int = OBSIDIAN_TICKER_LIMIT,
) -> dict:
    """Ghi toàn bộ artifacts Trạm 3 ra site/ và obsidian_vault/."""
    os.makedirs(site_dir, exist_ok=True)
    shards_dir = os.path.join(site_dir, "data", "s")
    shard_count = write_shards(shards, shards_dir)

    html_path = os.path.join(site_dir, "index.html")
    html_out = build_page(payload)
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_out)

    csv_path = os.path.join(site_dir, "signals.csv")
    export_csv(payload, csv_path)

    daily_md = build_obsidian_daily_md(payload)
    report_path = os.path.join(site_dir, "daily_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(daily_md)

    daily_dir = os.path.join(vault_dir, "daily")
    tickers_dir = os.path.join(vault_dir, "tickers")
    os.makedirs(daily_dir, exist_ok=True)
    os.makedirs(tickers_dir, exist_ok=True)

    vault_daily_path = os.path.join(daily_dir, f"{payload['latest_date']}.md")
    with open(vault_daily_path, "w", encoding="utf-8") as f:
        f.write(daily_md)

    # Chọn top N mã thanh khoản/Composite để xuất note Obsidian (0 = xuất tất cả)
    all_rows = [payload["insights"][t] for t in payload["tickers"]]
    if obsidian_ticker_limit and obsidian_ticker_limit > 0:
        ranked_for_vault = sorted(
            all_rows,
            key=lambda r: (
                r.get("avg_val_20d") if r.get("avg_val_20d") is not None else -1.0,
                r.get("composite_score") if r.get("composite_score") is not None else -1,
            ),
            reverse=True,
        )[:obsidian_ticker_limit]
    else:
        ranked_for_vault = all_rows

    ticker_written = 0
    for r in ranked_for_vault:
        tk = str(r["ticker"]).upper()
        if not re.match(r"^[A-Z0-9]{1,10}$", tk):
            continue
        t_path = os.path.join(tickers_dir, f"{tk}.md")
        existing = _extract_user_notes(t_path)
        t_news = (payload.get("news") or {}).get(tk) or []
        with open(t_path, "w", encoding="utf-8") as f:
            f.write(build_obsidian_ticker_md(r, t_news, payload["latest_date"], existing))
        ticker_written += 1

    return {
        "index_html": html_path,
        "index_kb": round(os.path.getsize(html_path) / 1024.0, 1),
        "shard_count": shard_count,
        "signals_csv": csv_path,
        "daily_report_md": report_path,
        "vault_daily_md": vault_daily_path,
        "vault_tickers": ticker_written,
    }


def main():
    from sqlalchemy import text

    print(f"=== [{VERSION}] TRẠM 3 — XUẤT DASHBOARD, SHARDS, CSV & OBSIDIAN VAULT ===")
    engine = make_engine()

    with engine.connect() as conn:
        def _safe_read(tbl: str, sql: str) -> pd.DataFrame:
            try:
                ok = conn.execute(text(f"SELECT to_regclass('public.{tbl}') IS NOT NULL")).scalar()
                if not ok:
                    return pd.DataFrame()
                return pd.read_sql(sql, conn)
            except Exception:
                return pd.DataFrame()

        ind_df = pd.read_sql("SELECT * FROM indicators ORDER BY ticker, trading_date", conn)
        if ind_df.empty:
            print("LỖI: Bảng indicators trống.")
            sys.exit(1)

        min_date = str(ind_df["trading_date"].astype(str).str.slice(0, 10).min())
        prices_df = pd.read_sql(
            text(
                "SELECT ticker, trading_date, open, high, low, close, volume, source "
                "FROM daily_prices WHERE trading_date >= :min_d ORDER BY ticker, trading_date"
            ),
            conn,
            params={"min_d": min_date},
        )
        bench_df = _safe_read(
            "market_benchmarks",
            "SELECT symbol, trading_date, close FROM market_benchmarks ORDER BY symbol, trading_date",
        )
        summary_df = _safe_read(
            "market_daily_summary",
            "SELECT * FROM market_daily_summary ORDER BY trading_date",
        )
        bt_df = _safe_read("score_backtest", "SELECT * FROM score_backtest")
        news_df = _safe_read(
            "market_news",
            "SELECT ticker, title, summary, url, source, published_at, sentiment "
            "FROM market_news ORDER BY published_at DESC",
        )
        universe_df = _safe_read(
            "stock_universe",
            "SELECT ticker, exchange, company_name, sector FROM stock_universe",
        )

    payload, shards = build_payload_and_shards(
        prices_df,
        ind_df,
        bench_df,
        summary_df,
        bt_df,
        news_df,
        universe_df=universe_df,
        inline_limit=INLINE_CHART_LIMIT,
        chart_sessions=CHART_SESSIONS,
    )
    stats = write_outputs(payload, shards, site_dir="site", vault_dir="obsidian_vault")
    print(
        f"Đã xuất {stats['index_html']} ({stats['index_kb']} KB, "
        f"nhúng {payload['health']['inline_charts']} mã) | "
        f"{stats['shard_count']} JSON shards | "
        f"{stats['signals_csv']} | {stats['daily_report_md']} | "
        f"Obsidian: daily + {stats['vault_tickers']} mã."
    )
    print(f"=== [{VERSION}] Hoàn tất Trạm 3! ===")


if __name__ == "__main__":
    main()
