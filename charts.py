import html
import json
import math
import os
import re
import sys
from datetime import datetime, timedelta, timezone
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sqlalchemy import text

from indicators import (
    ADX_STRONG,
    ADX_WEAK,
    CMF_INFLOW,
    CMF_OUTFLOW,
    MFI_OVERBOUGHT,
    MFI_OVERSOLD,
    RSI_OVERBOUGHT,
    RSI_OVERSOLD,
    make_engine,
)

VERSION = "V2.1"
PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"
VN_TZ = timezone(timedelta(hours=7))

REQUIRED_COLS = {"ticker", "trading_date", "close", "quant_score", "signal_badge", "insight_text"}

PAGE = """<!DOCTYPE html>
<html lang="vi" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>QuantPulse VN — Dashboard Phân Tích & Tin Tức Chứng Khoán</title>
<script src="__PLOTLY_SRC__"></script>
<style>
  :root[data-theme="dark"] {
    --bg: #0b1120;
    --surface: #111827;
    --surface-2: #1e293b;
    --border: #1f2937;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --accent-soft: rgba(56, 189, 248, 0.14);
    --green: #22c55e;
    --green-soft: rgba(34, 197, 94, 0.16);
    --red: #ef4444;
    --red-soft: rgba(239, 68, 68, 0.16);
    --amber: #f59e0b;
    --amber-soft: rgba(245, 158, 11, 0.16);
    --shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.45);
  }
  :root[data-theme="light"] {
    --bg: #f1f5f9;
    --surface: #ffffff;
    --surface-2: #f8fafc;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #64748b;
    --accent: #2563eb;
    --accent-soft: rgba(37, 99, 235, 0.10);
    --green: #16a34a;
    --green-soft: rgba(22, 163, 74, 0.12);
    --red: #dc2626;
    --red-soft: rgba(220, 38, 38, 0.12);
    --amber: #d97706;
    --amber-soft: rgba(217, 119, 6, 0.12);
    --shadow: 0 4px 16px -2px rgba(15, 23, 42, 0.06);
  }

  * { box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    transition: background 0.2s, color 0.2s;
  }
  .container { max-width: 1480px; margin: 0 auto; padding: 18px 22px 40px; }

  .topbar {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 14px; padding-bottom: 16px; border-bottom: 1px solid var(--border); margin-bottom: 18px;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .logo-badge {
    width: 38px; height: 38px; border-radius: 10px;
    background: linear-gradient(135deg, #2563eb, #06b6d4);
    display: flex; align-items: center; justify-content: center;
    color: #fff; font-weight: 800; font-size: 16px; letter-spacing: -0.5px;
  }
  .brand h1 { font-size: 19px; margin: 0; font-weight: 700; }
  .brand .sub { font-size: 12.5px; color: var(--muted); margin-top: 2px; }

  .controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .search-box, select, .theme-btn {
    background: var(--surface); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 12px; font-size: 13.5px; outline: none;
  }
  .search-box { width: 170px; }
  .search-box:focus, select:focus { border-color: var(--accent); }
  select { font-weight: 600; cursor: pointer; }
  .theme-btn { cursor: pointer; font-weight: 600; display: flex; align-items: center; gap: 6px; }
  .theme-btn:hover { border-color: var(--accent); }

  .briefing {
    background: var(--surface); border: 1px solid var(--border); border-left: 4px solid var(--accent);
    border-radius: 12px; padding: 14px 18px; margin-bottom: 18px; box-shadow: var(--shadow);
  }
  .briefing-title { font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.6px; color: var(--accent); margin-bottom: 4px; }
  .briefing-text { font-size: 14px; line-height: 1.55; margin: 0; }

  .kpi-grid {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 20px;
  }
  @media (max-width: 1024px) { .kpi-grid { grid-template-columns: repeat(2, 1fr); } }
  @media (max-width: 600px) { .kpi-grid { grid-template-columns: 1fr; } }
  .kpi-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 15px 17px; box-shadow: var(--shadow);
  }
  .kpi-label { font-size: 12px; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.4px; }
  .kpi-value { font-size: 22px; font-weight: 800; margin: 6px 0 8px; }
  .kpi-chips { display: flex; flex-wrap: wrap; gap: 6px; }
  .chip {
    font-size: 12px; font-weight: 600; padding: 3px 8px; border-radius: 6px;
    background: var(--surface-2); border: 1px solid var(--border); cursor: pointer;
  }
  .chip:hover { border-color: var(--accent); color: var(--accent); }

  .workspace {
    display: grid; grid-template-columns: minmax(0, 1.85fr) minmax(320px, 1fr); gap: 18px; margin-bottom: 24px;
  }
  @media (max-width: 1100px) { .workspace { grid-template-columns: 1fr; } }

  .card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 16px; box-shadow: var(--shadow);
  }
  .side-stack { display: flex; flex-direction: column; gap: 18px; }

  .chart-fallback {
    padding: 36px 20px; text-align: center; color: var(--muted);
    background: var(--surface-2); border: 1px dashed var(--border); border-radius: 10px;
  }

  .insight-header { display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; margin-bottom: 12px; }
  .ticker-big { font-size: 24px; font-weight: 800; line-height: 1.1; }
  .price-line { font-size: 14px; color: var(--muted); margin-top: 4px; }
  .score-box {
    text-align: right; background: var(--surface-2); border: 1px solid var(--border);
    padding: 8px 12px; border-radius: 10px;
  }
  .score-num { font-size: 20px; font-weight: 800; color: var(--accent); }
  .score-lbl { font-size: 11px; color: var(--muted); text-transform: uppercase; }

  .badge {
    display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700;
  }
  .b-bull { background: var(--green-soft); color: var(--green); }
  .b-bear { background: var(--red-soft); color: var(--red); }
  .b-neutral { background: var(--amber-soft); color: var(--amber); }

  .mini-metrics {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin: 12px 0;
  }
  .mm { background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }
  .mm span { display: block; font-size: 11px; color: var(--muted); }
  .mm strong { font-size: 13.5px; }

  .insight-body {
    font-size: 13.5px; line-height: 1.6; background: var(--surface-2);
    border: 1px solid var(--border); border-radius: 10px; padding: 12px; margin: 0;
  }

  .news-tabs { display: flex; gap: 8px; margin-bottom: 12px; border-bottom: 1px solid var(--border); padding-bottom: 10px; flex-wrap: wrap; }
  .tab-btn {
    background: transparent; border: 1px solid transparent; color: var(--muted);
    padding: 6px 11px; border-radius: 7px; font-size: 12.5px; font-weight: 700; cursor: pointer;
  }
  .tab-btn.active { background: var(--accent-soft); color: var(--accent); border-color: rgba(56, 189, 248, 0.3); }
  .news-note { font-size: 12px; color: var(--muted); margin-bottom: 8px; font-style: italic; }
  .news-list { display: flex; flex-direction: column; gap: 10px; max-height: 430px; overflow-y: auto; padding-right: 4px; }
  .news-item {
    display: block; text-decoration: none; color: inherit; background: var(--surface-2);
    border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px; transition: border-color 0.15s;
  }
  .news-item:hover { border-color: var(--accent); }
  .news-meta { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 11.5px; color: var(--muted); margin-bottom: 5px; }
  .news-title { font-size: 13px; font-weight: 600; line-height: 1.4; }
  .news-summary { font-size: 12px; color: var(--muted); margin-top: 4px; line-height: 1.4; }

  .table-toolbar {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 10px; margin-bottom: 12px;
  }
  .filter-pills { display: flex; flex-wrap: wrap; gap: 6px; }
  .pill {
    background: var(--surface-2); color: var(--muted); border: 1px solid var(--border);
    padding: 6px 11px; border-radius: 999px; font-size: 12.5px; font-weight: 600; cursor: pointer;
  }
  .pill.active { background: var(--accent); color: #fff; border-color: var(--accent); }

  .table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 10px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }
  th { background: var(--surface-2); color: var(--muted); font-weight: 700; font-size: 12px; text-transform: uppercase; }
  td.left, th.left { text-align: left; }
  tbody tr { cursor: pointer; transition: background 0.12s; }
  tbody tr:hover { background: var(--surface-2); }
  tbody tr.active { background: var(--accent-soft); }
  .up { color: var(--green); font-weight: 700; }
  .down { color: var(--red); font-weight: 700; }
</style>
</head>
<body>
<div class="container">
  <div class="topbar">
    <div class="brand">
      <div class="logo-badge">QP</div>
      <div>
        <h1>QuantPulse VN Dashboard</h1>
        <div class="sub">Dữ liệu tự động 17:15 T2–T6 · Bản __VERSION__ · Cập nhật: __UPDATED__</div>
      </div>
    </div>
    <div class="controls">
      <input type="text" id="quick-search" class="search-box" placeholder="Tìm mã (VD: HPG, FPT)..." oninput="filterTable()">
      <select id="ticker-select" onchange="show(this.value)">__OPTIONS__</select>
      <button class="theme-btn" id="theme-toggle" onclick="toggleTheme()">☀️ Giao diện Sáng</button>
    </div>
  </div>

  <div class="briefing">
    <div class="briefing-title">Tổng quan dòng tiền & xu hướng phiên gần nhất</div>
    <p class="briefing-text">__MARKET_BRIEF__</p>
  </div>

  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-label">Độ rộng thị trường (Trên MA20)</div>
      <div class="kpi-value">__BREADTH_PCT__% <span style="font-size:13px;font-weight:600;color:var(--muted)">(__ABOVE_MA20__/__TOTAL_COUNT__ mã)</span></div>
      <div class="kpi-chips">
        <span class="chip" onclick="setFilter('bull')">🟢 Tích cực: __BULL_COUNT__</span>
        <span class="chip" onclick="setFilter('bear')">🔴 Tiêu cực: __BEAR_COUNT__</span>
      </div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Top Điểm Quant Cao Nhất</div>
      <div class="kpi-value" style="color:var(--green)">__TOP1_TICKER__ · __TOP1_SCORE__đ</div>
      <div class="kpi-chips">__TOP_QUANT_CHIPS__</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Hút Dòng Tiền Mạnh Nhất (CMF)</div>
      <div class="kpi-value" style="color:var(--accent)">__CMF1_TICKER__ · __CMF1_VAL__</div>
      <div class="kpi-chips">__TOP_CMF_CHIPS__</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Vùng Quá Bán / Cơ Hội Đảo Chiều</div>
      <div class="kpi-value" style="color:var(--amber)">__OVERSOLD_COUNT__ mã RSI &lt; 35</div>
      <div class="kpi-chips">__OVERSOLD_CHIPS__</div>
    </div>
  </div>

  <div class="workspace">
    <div class="card">
      <div id="chart"></div>
    </div>

    <div class="side-stack">
      <div class="card" id="insight-card">
        <div class="insight-header">
          <div>
            <div class="ticker-big" id="ins-ticker">—</div>
            <div class="price-line" id="ins-price">—</div>
          </div>
          <div class="score-box">
            <div class="score-num" id="ins-score">—</div>
            <div class="score-lbl">Điểm Quant</div>
          </div>
        </div>
        <div style="margin-bottom:10px;"><span class="badge b-neutral" id="ins-badge">—</span></div>
        <div class="mini-metrics">
          <div class="mm"><span>Biến động 5 phiên</span><strong id="ins-5d">—</strong></div>
          <div class="mm"><span>KL vs TB 20 phiên</span><strong id="ins-vol">—</strong></div>
          <div class="mm"><span>Trạng thái ADX</span><strong id="ins-adx">—</strong></div>
        </div>
        <p class="insight-body" id="ins-text">Đang tải nhận định...</p>
      </div>

      <div class="card">
        <div class="news-tabs">
          <button class="tab-btn active" id="tab-ticker" onclick="switchNewsTab('ticker')">Tin mã <span id="news-ticker-lbl">—</span> (<span id="news-ticker-cnt">0</span>)</button>
          <button class="tab-btn" id="tab-market" onclick="switchNewsTab('market')">Tin thị trường (<span id="news-market-cnt">0</span>)</button>
        </div>
        <div class="news-note" id="news-note" style="display:none;"></div>
        <div class="news-list" id="news-list"></div>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="table-toolbar">
      <div style="font-weight:700;font-size:15px;">Bộ lọc & Xếp hạng Cổ phiếu</div>
      <div class="filter-pills">
        <button class="pill active" data-f="all" onclick="setFilter('all')">Tất cả (__TOTAL_COUNT__)</button>
        <button class="pill" data-f="bull" onclick="setFilter('bull')">Tín hiệu Mua / Tích cực</button>
        <button class="pill" data-f="inflow" onclick="setFilter('inflow')">Dòng tiền vào (CMF &gt; 0.05)</button>
        <button class="pill" data-f="oversold" onclick="setFilter('oversold')">Quá bán (RSI &lt; 35)</button>
        <button class="pill" data-f="bear" onclick="setFilter('bear')">Áp lực giảm</button>
      </div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th class="left">Mã</th>
            <th>Điểm</th>
            <th class="left">Tín hiệu</th>
            <th>Giá đóng</th>
            <th>1D %</th>
            <th>5D %</th>
            <th>KL/TB20</th>
            <th>RSI (14)</th>
            <th>MFI (14)</th>
            <th>CMF (20)</th>
            <th>ADX (14)</th>
            <th class="left">Xu hướng</th>
          </tr>
        </thead>
        <tbody id="screener-body">__ROWS__</tbody>
      </table>
    </div>
  </div>
</div>

<script>
const FIGS = __FIGS__;
const INSIGHTS = __INSIGHTS__;
const NEWS_DATA = __NEWS_DATA__;

let currentTicker = "";
let currentNewsTab = "ticker";
let currentFilter = "all";

function escHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function safeUrl(u) {
  const s = String(u ?? "").trim();
  return (s.startsWith("https://") || s.startsWith("http://")) ? s : "#";
}

function fmtNum(v, digits = 2, showSign = false) {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
  const n = Number(v);
  const s = n.toFixed(digits);
  return (showSign && n >= 0) ? "+" + s : s;
}

function badgeClass(score) {
  if (score >= 60) return "badge b-bull";
  if (score < 45) return "badge b-bear";
  return "badge b-neutral";
}

function sentimentClass(sent) {
  if (sent === "Tích cực") return "badge b-bull";
  if (sent === "Tiêu cực") return "badge b-bear";
  return "badge b-neutral";
}

function applyChartTheme(layout) {
  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  const bg = isDark ? "#111827" : "#ffffff";
  const fg = isDark ? "#e2e8f0" : "#0f172a";
  const grid = isDark ? "#1f2937" : "#e2e8f0";
  const copy = JSON.parse(JSON.stringify(layout));
  copy.paper_bgcolor = bg;
  copy.plot_bgcolor = bg;
  copy.font = { color: fg, size: 12 };
  copy.legend = Object.assign({}, copy.legend || {}, { font: { color: fg } });
  copy.hoverlabel = { bgcolor: isDark ? "#0f172a" : "#ffffff", font: { color: fg } };
  if (Array.isArray(copy.annotations)) {
    copy.annotations = copy.annotations.map(a => Object.assign({}, a, { font: Object.assign({}, a.font || {}, { color: fg }) }));
  }
  Object.keys(copy).forEach(k => {
    if (k.startsWith("xaxis") || k.startsWith("yaxis")) {
      copy[k].gridcolor = grid;
      copy[k].zerolinecolor = grid;
      copy[k].tickfont = { color: fg };
    }
  });
  return copy;
}

function renderChartSafe(ticker) {
  const el = document.getElementById("chart");
  if (!el) return;
  if (typeof Plotly === "undefined") {
    el.innerHTML = '<div class="chart-fallback">Không tải được thư viện biểu đồ Plotly CDN (vui lòng kiểm tra kết nối mạng hoặc thử tải lại trang). Phần Insight, KPI và Tin tức vẫn hiển thị đầy đủ.</div>';
    return;
  }
  try {
    const spec = FIGS[ticker];
    if (!spec) return;
    Plotly.react("chart", spec.data, applyChartTheme(spec.layout), { responsive: true });
  } catch (err) {
    console.error("Plotly render error:", err);
    el.innerHTML = '<div class="chart-fallback">Không thể vẽ biểu đồ cho mã ' + escHtml(ticker) + '. Vui lòng thử chọn mã khác hoặc xem Console.</div>';
  }
}

function renderNews() {
  const listEl = document.getElementById("news-list");
  const noteEl = document.getElementById("news-note");
  const tickerItems = NEWS_DATA[currentTicker] || [];
  const marketItems = NEWS_DATA["MARKET"] || [];

  document.getElementById("news-ticker-cnt").textContent = String(tickerItems.length);
  document.getElementById("news-market-cnt").textContent = String(marketItems.length);

  let items = [];
  if (currentNewsTab === "ticker") {
    if (tickerItems.length) {
      items = tickerItems;
      noteEl.style.display = "none";
    } else if (marketItems.length) {
      items = marketItems;
      noteEl.textContent = `Chưa có bài báo gắn riêng mã ${currentTicker} — đang hiển thị tạm tin thị trường chung.`;
      noteEl.style.display = "block";
    } else {
      noteEl.style.display = "none";
    }
  } else {
    items = marketItems;
    noteEl.style.display = "none";
  }

  if (!items.length) {
    listEl.innerHTML = '<div style="color:var(--muted);font-size:13px;padding:8px 0;">Chưa có tin tức trong bảng <code>market_news</code>. Hãy kiểm tra log Trạm 1 (<code>scraper.py</code>) trên GitHub Actions.</div>';
    return;
  }

  listEl.innerHTML = items.slice(0, 15).map(n => `
    <a class="news-item" href="${escHtml(safeUrl(n.url))}" target="_blank" rel="noopener noreferrer">
      <div class="news-meta">
        <span><strong>${escHtml(n.source)}</strong> · ${escHtml(n.published_at)}</span>
        <span class="${sentimentClass(n.sentiment)}">${escHtml(n.sentiment)}</span>
      </div>
      <div class="news-title">${escHtml(n.title)}</div>
      ${n.summary ? `<div class="news-summary">${escHtml(n.summary)}</div>` : ""}
    </a>
  `).join("");
}

function switchNewsTab(tab) {
  currentNewsTab = tab;
  document.getElementById("tab-ticker").classList.toggle("active", tab === "ticker");
  document.getElementById("tab-market").classList.toggle("active", tab === "market");
  renderNews();
}

function show(ticker) {
  if (!FIGS[ticker] && !INSIGHTS[ticker]) return;
  currentTicker = ticker;

  // Cập nhật Insight, Tin tức và bảng TRƯỚC để không bao giờ bị chặn nếu Plotly lỗi
  document.getElementById("ticker-select").value = ticker;
  document.getElementById("news-ticker-lbl").textContent = ticker;

  const info = INSIGHTS[ticker];
  if (info) {
    document.getElementById("ins-ticker").textContent = `${ticker} (${info.date})`;
    const p1d = info.pct_1d !== null && Number.isFinite(info.pct_1d)
      ? `${fmtNum(info.pct_1d, 2, true)}%`
      : "—";
    document.getElementById("ins-price").innerHTML = `Giá đóng: <strong>${fmtNum(info.close, 2)}</strong> (${p1d})`;
    document.getElementById("ins-score").textContent = `${info.score}/100`;
    const b = document.getElementById("ins-badge");
    b.textContent = info.signal;
    b.className = badgeClass(info.score);
    document.getElementById("ins-5d").textContent = info.pct_5d !== null ? `${fmtNum(info.pct_5d, 2, true)}%` : "—";
    document.getElementById("ins-vol").textContent = info.vol_ratio !== null ? `${fmtNum(info.vol_ratio, 2)}x` : "—";
    document.getElementById("ins-adx").textContent = `${fmtNum(info.adx, 1)} (${info.adx_label})`;
    document.getElementById("ins-text").textContent = info.insight || "Chưa có nhận định cho mã này.";
  }

  document.querySelectorAll("#screener-body tr").forEach(tr => {
    tr.classList.toggle("active", tr.dataset.ticker === ticker);
  });

  renderNews();
  try {
    history.replaceState(null, "", "#" + ticker);
  } catch (e) {}

  renderChartSafe(ticker);
}

function toggleTheme() {
  const root = document.documentElement;
  const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
  root.setAttribute("data-theme", next);
  document.getElementById("theme-toggle").textContent = next === "dark" ? "☀️ Giao diện Sáng" : "🌙 Giao diện Tối";
  if (currentTicker) {
    renderChartSafe(currentTicker);
  }
}

function setFilter(f) {
  currentFilter = f;
  document.querySelectorAll(".pill").forEach(p => {
    p.classList.toggle("active", p.dataset.f === f);
  });
  filterTable();
}

function filterTable() {
  const q = document.getElementById("quick-search").value.trim().toUpperCase();
  document.querySelectorAll("#screener-body tr").forEach(tr => {
    const t = tr.dataset.ticker;
    const score = parseFloat(tr.dataset.score);
    const cmf = parseFloat(tr.dataset.cmf);
    const rsi = parseFloat(tr.dataset.rsi);

    let matchFilter = true;
    if (currentFilter === "bull") matchFilter = score >= 60;
    else if (currentFilter === "bear") matchFilter = score < 45;
    else if (currentFilter === "inflow") matchFilter = cmf > 0.05;
    else if (currentFilter === "oversold") matchFilter = rsi < 35;

    const matchSearch = !q || t.includes(q);
    tr.style.display = (matchFilter && matchSearch) ? "" : "none";
  });
}

window.addEventListener("DOMContentLoaded", () => {
  const hashTicker = location.hash.replace("#", "").toUpperCase();
  const keys = Object.keys(INSIGHTS);
  const firstTicker = keys.length ? keys[0] : Object.keys(FIGS)[0];
  show((INSIGHTS[hashTicker] || FIGS[hashTicker]) ? hashTicker : firstTicker);
});
</script>
</body>
</html>
"""


def safe_num(val, default=None):
    if pd.isna(val):
        return default
    f = float(val)
    return f if math.isfinite(f) else default


def add_warmup_line(fig, x, y, name, color, row, reliable_after):
    n = len(x)
    if n <= reliable_after:
        fig.add_trace(
            go.Scatter(
                x=x, y=y, name=name, mode="lines",
                line={"color": color, "width": 1.6, "dash": "dash"},
                opacity=0.45, showlegend=True,
            ),
            row=row, col=1,
        )
        return

    fig.add_trace(
        go.Scatter(
            x=x.iloc[:reliable_after], y=y.iloc[:reliable_after],
            name=f"{name} (khởi động)", mode="lines",
            line={"color": color, "width": 1.5, "dash": "dash"},
            opacity=0.45, showlegend=False,
        ),
        row=row, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x.iloc[reliable_after - 1 :], y=y.iloc[reliable_after - 1 :],
            name=name, mode="lines",
            line={"color": color, "width": 1.8},
            showlegend=True,
        ),
        row=row, col=1,
    )


def add_zone_lines(fig, low_val, high_val, row):
    fig.add_hrect(
        y0=low_val, y1=high_val,
        fillcolor="rgba(148, 163, 184, 0.12)", line_width=0,
        row=row, col=1,
    )
    for level in (low_val, high_val):
        fig.add_hline(
            y=level, line_dash="dash", line_color="#64748b", line_width=1,
            row=row, col=1,
        )


def build_figure(df: pd.DataFrame) -> go.Figure:
    x = df["trading_date"].astype(str)
    ticker = df["ticker"].iloc[0]

    fig = make_subplots(
        rows=5,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.34, 0.165, 0.165, 0.165, 0.165],
        subplot_titles=(
            f"{ticker} — Giá đóng cửa & MA20 / MA50",
            "RSI (14)",
            "MFI (14)",
            "CMF (20) — Dòng tiền",
            "ADX (14) & +DI / −DI",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=x, y=df["close"], name="Giá đóng", mode="lines",
            line={"color": "#38bdf8", "width": 2.4},
        ),
        row=1, col=1,
    )
    if "ma20" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=x, y=df["ma20"], name="MA20", mode="lines",
                line={"color": "#f59e0b", "width": 1.4},
            ),
            row=1, col=1,
        )
    if "ma50" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=x, y=df["ma50"], name="MA50", mode="lines",
                line={"color": "#a855f7", "width": 1.4, "dash": "dot"},
            ),
            row=1, col=1,
        )

    add_warmup_line(fig, x, df["rsi_14"], "RSI 14", "#8b5cf6", row=2, reliable_after=45)
    add_zone_lines(fig, RSI_OVERSOLD, RSI_OVERBOUGHT, row=2)

    fig.add_trace(
        go.Scatter(
            x=x, y=df["mfi_14"], name="MFI 14", mode="lines",
            line={"color": "#06b6d4", "width": 1.8},
        ),
        row=3, col=1,
    )
    add_zone_lines(fig, MFI_OVERSOLD, MFI_OVERBOUGHT, row=3)

    cmf_colors = [
        "#22c55e" if (pd.notna(v) and v >= 0) else "#ef4444" for v in df["cmf_20"]
    ]
    fig.add_trace(
        go.Bar(x=x, y=df["cmf_20"], name="CMF 20", marker_color=cmf_colors),
        row=4, col=1,
    )
    for level in (CMF_OUTFLOW, CMF_INFLOW):
        fig.add_hline(
            y=level, line_dash="dot", line_color="#64748b", line_width=1,
            row=4, col=1,
        )

    add_warmup_line(fig, x, df["adx_14"], "ADX 14", "#eab308", row=5, reliable_after=70)
    add_warmup_line(fig, x, df["plus_di_14"], "+DI", "#22c55e", row=5, reliable_after=45)
    add_warmup_line(fig, x, df["minus_di_14"], "-DI", "#ef4444", row=5, reliable_after=45)
    add_zone_lines(fig, ADX_WEAK, ADX_STRONG, row=5)

    all_bdays = pd.bdate_range(df["trading_date"].min(), df["trading_date"].max())
    actual_dates = set(pd.to_datetime(df["trading_date"]))
    holidays = [d.strftime("%Y-%m-%d") for d in all_bdays if d not in actual_dates]

    rangebreaks = [{"bounds": ["sat", "mon"]}]
    if holidays:
        rangebreaks.append({"values": holidays})

    fig.update_xaxes(rangebreaks=rangebreaks, type="date")
    fig.update_layout(
        height=880,
        margin={"l": 50, "r": 20, "t": 42, "b": 30},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
    )
    return fig


def fmt(val, digits=2):
    return "—" if pd.isna(val) else f"{val:.{digits}f}"


def make_chip(ticker_str: str, label_str: str) -> str:
    safe_t = html.escape(ticker_str, quote=True)
    safe_lbl = html.escape(label_str)
    return f'<span class="chip" onclick="show(\'{safe_t}\')">{safe_lbl}</span>'


def build_page(df: pd.DataFrame, news_df: pd.DataFrame) -> str:
    df = df.sort_values(["ticker", "trading_date"]).reset_index(drop=True)
    df["adx_3_ago"] = df.groupby("ticker")["adx_14"].shift(3)

    figs_parts = []
    options_parts = []
    for ticker, group in df.groupby("ticker", sort=True):
        t_key = json.dumps(str(ticker), ensure_ascii=False).replace("</", "<\\/")
        safe_t = html.escape(str(ticker), quote=True)
        fig_json = build_figure(group).to_json().replace("</", "<\\/")
        figs_parts.append(f"{t_key}: {fig_json}")
        options_parts.append(f'<option value="{safe_t}">{safe_t}</option>')

    latest = df.groupby("ticker", sort=True).tail(1).copy()
    latest_sorted = latest.sort_values("quant_score", ascending=False)

    total_count = len(latest)
    above_ma20 = int((latest["close"] > latest["ma20"]).sum())
    breadth_pct = round(above_ma20 * 100 / max(1, total_count))
    bull_count = int((latest["quant_score"] >= 60).sum())
    bear_count = int((latest["quant_score"] < 45).sum())

    top_quant = latest_sorted.head(3)
    top1_ticker = html.escape(str(top_quant.iloc[0]["ticker"]))
    top1_score = int(top_quant.iloc[0]["quant_score"]) if pd.notna(top_quant.iloc[0]["quant_score"]) else 50
    top_quant_chips = "".join(
        make_chip(
            str(r.ticker),
            f"{r.ticker} ({int(r.quant_score) if pd.notna(r.quant_score) else 50}đ)",
        )
        for r in top_quant.itertuples(index=False)
    )

    top_cmf = latest.sort_values("cmf_20", ascending=False).head(3)
    cmf1_ticker = html.escape(str(top_cmf.iloc[0]["ticker"]))
    cmf1_raw = safe_num(top_cmf.iloc[0]["cmf_20"])
    cmf1_val = f"{cmf1_raw:+.3f}" if cmf1_raw is not None else "—"
    top_cmf_chips = "".join(
        make_chip(
            str(r.ticker),
            f"{r.ticker} ({float(r.cmf_20):+.2f})" if pd.notna(r.cmf_20) else f"{r.ticker} (—)",
        )
        for r in top_cmf.itertuples(index=False)
    )

    oversold_df = latest[latest["rsi_14"] < 35].sort_values("rsi_14", ascending=True)
    oversold_count = len(oversold_df)
    oversold_chips = (
        "".join(
            make_chip(str(r.ticker), f"{r.ticker} (RSI {float(r.rsi_14):.1f})")
            for r in oversold_df.head(3).itertuples(index=False)
        )
        or '<span class="chip">Không có mã quá bán</span>'
    )

    if breadth_pct >= 60:
        market_tone = "Tích cực — Dòng tiền lan tỏa rộng"
    elif breadth_pct >= 40:
        market_tone = "Phân hóa — Dòng tiền chọn lọc nhóm dẫn dắt"
    else:
        market_tone = "Thận trọng — Áp lực điều chỉnh chiếm ưu thế"

    top_names = ", ".join(top_quant["ticker"].astype(str).tolist())
    market_brief = (
        f"Trạng thái chung: <strong>{market_tone}</strong>. "
        f"Có <strong>{above_ma20}/{total_count}</strong> mã ({breadth_pct}%) giữ vững trên đường MA20; "
        f"<strong>{bull_count}</strong> mã đạt tín hiệu tích cực và <strong>{bear_count}</strong> mã chịu áp lực giảm. "
        f"Nhóm dẫn đầu điểm sức mạnh gồm <strong>{html.escape(top_names)}</strong>."
    )

    insights_map = {}
    rows_parts = []
    for row in latest_sorted.itertuples(index=False):
        safe_t = html.escape(str(row.ticker), quote=True)
        score = int(row.quant_score) if pd.notna(row.quant_score) else 50
        p1d = safe_num(row.pct_1d)
        p5d = safe_num(row.pct_5d)
        v_rat = safe_num(row.vol_ratio)
        cmf_v = safe_num(row.cmf_20)
        rsi_v = safe_num(row.rsi_14)
        adx_v = safe_num(row.adx_14)

        insights_map[str(row.ticker)] = {
            "date": str(row.trading_date),
            "close": safe_num(row.close),
            "pct_1d": p1d,
            "pct_5d": p5d,
            "vol_ratio": v_rat,
            "adx": adx_v,
            "adx_label": str(row.adx_label or "đi ngang"),
            "score": score,
            "signal": str(row.signal_badge or "Trung tính"),
            "insight": str(row.insight_text or ""),
        }

        b_cls = "b-bull" if score >= 60 else ("b-bear" if score < 45 else "b-neutral")
        p1d_cls = "up" if (p1d is not None and p1d >= 0) else ("down" if p1d is not None else "")
        p5d_cls = "up" if (p5d is not None and p5d >= 0) else ("down" if p5d is not None else "")

        arrow = ""
        if pd.notna(row.adx_14) and pd.notna(row.adx_3_ago):
            arrow = " ↑" if row.adx_14 > row.adx_3_ago else (" ↓" if row.adx_14 < row.adx_3_ago else "")

        sig_txt = html.escape(str(row.signal_badge or ""))
        adx_txt = html.escape(str(row.adx_label or ""))
        cmf_attr = f"{cmf_v:.3f}" if cmf_v is not None else "NaN"
        rsi_attr = f"{rsi_v:.2f}" if rsi_v is not None else "NaN"
        p1d_txt = f"{p1d:+.2f}%" if p1d is not None else "—"
        p5d_txt = f"{p5d:+.2f}%" if p5d is not None else "—"
        v_txt = f"{v_rat:.2f}x" if v_rat is not None else "—"
        cmf_txt = f"{cmf_v:+.3f}" if cmf_v is not None else "—"

        rows_parts.append(
            f'<tr data-ticker="{safe_t}" data-score="{score}" data-cmf="{cmf_attr}" data-rsi="{rsi_attr}" onclick="show(\'{safe_t}\')">'
            f'<td class="left"><strong>{safe_t}</strong></td>'
            f"<td><strong>{score}</strong></td>"
            f'<td class="left"><span class="badge {b_cls}">{sig_txt}</span></td>'
            f"<td>{fmt(row.close)}</td>"
            f'<td class="{p1d_cls}">{p1d_txt}</td>'
            f'<td class="{p5d_cls}">{p5d_txt}</td>'
            f"<td>{v_txt}</td>"
            f"<td>{fmt(row.rsi_14)}</td>"
            f"<td>{fmt(row.mfi_14)}</td>"
            f"<td>{cmf_txt}</td>"
            f"<td>{fmt(row.adx_14)}{arrow}</td>"
            f'<td class="left">{adx_txt}</td>'
            f"</tr>"
        )

    news_map = {}
    if not news_df.empty:
        for t_key, grp in news_df.groupby("ticker"):
            news_map[str(t_key)] = [
                {
                    "title": str(r.title or ""),
                    "summary": str(getattr(r, "summary", "") or ""),
                    "url": str(r.url or ""),
                    "source": str(r.source or ""),
                    "published_at": str(r.published_at or ""),
                    "sentiment": str(r.sentiment or "Trung tính"),
                }
                for r in grp.head(15).itertuples(index=False)
            ]

    updated_str = datetime.now(VN_TZ).strftime("%Y-%m-%d %H:%M (Giờ VN)")
    replacements = {
        "__VERSION__": VERSION,
        "__PLOTLY_SRC__": PLOTLY_CDN,
        "__UPDATED__": html.escape(updated_str),
        "__OPTIONS__": "\n".join(options_parts),
        "__MARKET_BRIEF__": market_brief,
        "__BREADTH_PCT__": str(breadth_pct),
        "__ABOVE_MA20__": str(above_ma20),
        "__TOTAL_COUNT__": str(total_count),
        "__BULL_COUNT__": str(bull_count),
        "__BEAR_COUNT__": str(bear_count),
        "__TOP1_TICKER__": top1_ticker,
        "__TOP1_SCORE__": str(top1_score),
        "__TOP_QUANT_CHIPS__": top_quant_chips,
        "__CMF1_TICKER__": cmf1_ticker,
        "__CMF1_VAL__": cmf1_val,
        "__TOP_CMF_CHIPS__": top_cmf_chips,
        "__OVERSOLD_COUNT__": str(oversold_count),
        "__OVERSOLD_CHIPS__": oversold_chips,
        "__ROWS__": "\n".join(rows_parts),
        "__FIGS__": "{\n" + ",\n".join(figs_parts) + "\n}",
        "__INSIGHTS__": json.dumps(insights_map, ensure_ascii=False, allow_nan=False).replace("</", "<\\/"),
        "__NEWS_DATA__": json.dumps(news_map, ensure_ascii=False, allow_nan=False).replace("</", "<\\/"),
    }
    # Thay thế 1 lượt (single-pass) để dữ liệu JSON không bị chạm nhầm vào placeholder khác
    pattern = re.compile("|".join(re.escape(k) for k in replacements))
    return pattern.sub(lambda m: replacements[m.group(0)], PAGE)


def run():
    print(f"=== [{VERSION}] BẮT ĐẦU XUẤT DASHBOARD QUANTPULSE VN ===")
    engine = make_engine()
    with engine.connect() as conn:
        df = pd.read_sql(
            text("SELECT * FROM indicators ORDER BY ticker, trading_date"), conn
        )
        try:
            news_df = pd.read_sql(
                text("SELECT * FROM market_news ORDER BY published_at DESC"), conn
            )
        except Exception as exc:
            print(f"CẢNH BÁO: Chưa đọc được bảng market_news ({exc}).")
            news_df = pd.DataFrame()

    if df.empty:
        print("LỖI: Bảng indicators trống, không thể vẽ biểu đồ.")
        sys.exit(1)

    missing_cols = REQUIRED_COLS - set(df.columns)
    if missing_cols:
        print(
            f"LỖI: Bảng indicators thiếu các cột {sorted(missing_cols)}. "
            "Vui lòng chạy lại indicators.py bản V2.1 trước khi chạy charts.py."
        )
        sys.exit(1)

    os.makedirs("site", exist_ok=True)
    out_path = os.path.join("site", "index.html")
    html_text = build_page(df, news_df)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_text)

    n_tickers = df["ticker"].nunique()
    mkt_cnt = int((news_df["ticker"] == "MARKET").sum()) if not news_df.empty else 0
    tk_cnt = int((news_df["ticker"] != "MARKET").sum()) if not news_df.empty else 0
    print(
        f"=== [{VERSION}] Đã xuất Dashboard QuantPulse VN thành công tại: {out_path} "
        f"({len(html_text):,} bytes | {n_tickers} mã | {mkt_cnt} tin thị trường, {tk_cnt} tin theo mã) ==="
    )


if __name__ == "__main__":
    run()
