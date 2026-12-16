import html
import os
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

PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"
VN_TZ = timezone(timedelta(hours=7))

PAGE = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Quant Data Pipeline — Bảng Chỉ Báo Kỹ Thuật</title>
<script src="__PLOTLY_SRC__"></script>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; padding: 20px; background: #f8fafc; color: #0f172a; }
  .header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 16px; }
  h1 { font-size: 20px; margin: 0; }
  .meta { color: #64748b; font-size: 13px; }
  select { padding: 8px 12px; font-size: 15px; border-radius: 6px; border: 1px solid #cbd5e1; background: #fff; font-weight: 600; }
  #chart { background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px; margin-bottom: 24px; }
  .table-wrap { overflow-x: auto; background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 9px 12px; border-bottom: 1px solid #f1f5f9; text-align: right; white-space: nowrap; }
  th { background: #f1f5f9; font-weight: 600; position: sticky; top: 0; }
  td:first-child, th:first-child, td:nth-child(2), th:nth-child(2), td.lbl, th.lbl { text-align: left; }
  tr { cursor: pointer; }
  tr:hover { background: #f8fafc; }
  tr.active { background: #e0f2fe; font-weight: 600; }
</style>
</head>
<body>
  <div class="header">
    <div>
      <h1>Bảng Chỉ Báo Kỹ Thuật Chứng Khoán</h1>
      <div class="meta">Cập nhật: __UPDATED__ · Nét đứt mờ là giai đoạn khởi động (warm-up)</div>
    </div>
    <div>
      <label for="ticker-select">Chọn mã: </label>
      <select id="ticker-select" onchange="show(this.value)">__OPTIONS__</select>
    </div>
  </div>
  <div id="chart"></div>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>Mã</th>
          <th>Ngày</th>
          <th>Giá đóng</th>
          <th>RSI (14)</th>
          <th class="lbl">Trạng thái RSI</th>
          <th>MFI (14)</th>
          <th class="lbl">Trạng thái MFI</th>
          <th>CMF (20)</th>
          <th class="lbl">Dòng tiền CMF</th>
          <th>ADX (14)</th>
          <th class="lbl">Xu hướng ADX</th>
        </tr>
      </thead>
      <tbody>__ROWS__</tbody>
    </table>
  </div>
<script>
const FIGS = __FIGS__;
function show(ticker) {
  if (!FIGS[ticker]) return;
  const spec = FIGS[ticker];
  Plotly.react("chart", spec.data, spec.layout, { responsive: true });
  document.getElementById("ticker-select").value = ticker;
  document.querySelectorAll("tbody tr").forEach(tr => {
    tr.classList.toggle("active", tr.dataset.ticker === ticker);
  });
  history.replaceState(null, "", "#" + ticker);
}
window.addEventListener("DOMContentLoaded", () => {
  const hashTicker = location.hash.replace("#", "").toUpperCase();
  const firstTicker = Object.keys(FIGS)[0];
  show(FIGS[hashTicker] ? hashTicker : firstTicker);
});
</script>
</body>
</html>
"""


def add_warmup_line(fig, x, y, name, color, row, reliable_after):
    n = len(x)
    if n <= reliable_after:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                name=name,
                mode="lines",
                line={"color": color, "width": 1.6, "dash": "dash"},
                opacity=0.45,
                showlegend=True,
            ),
            row=row,
            col=1,
        )
        return

    fig.add_trace(
        go.Scatter(
            x=x.iloc[:reliable_after],
            y=y.iloc[:reliable_after],
            name=f"{name} (khởi động)",
            mode="lines",
            line={"color": color, "width": 1.5, "dash": "dash"},
            opacity=0.45,
            showlegend=False,
        ),
        row=row,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x.iloc[reliable_after - 1 :],
            y=y.iloc[reliable_after - 1 :],
            name=name,
            mode="lines",
            line={"color": color, "width": 1.8},
            showlegend=True,
        ),
        row=row,
        col=1,
    )


def add_zone_lines(fig, low_val, high_val, row):
    fig.add_hrect(
        y0=low_val,
        y1=high_val,
        fillcolor="rgba(148, 163, 184, 0.14)",
        line_width=0,
        row=row,
        col=1,
    )
    for level in (low_val, high_val):
        fig.add_hline(
            y=level,
            line_dash="dash",
            line_color="#94a3b8",
            line_width=1,
            row=row,
            col=1,
        )


def build_figure(df: pd.DataFrame) -> go.Figure:
    x = df["trading_date"].astype(str)
    ticker = df["ticker"].iloc[0]

    fig = make_subplots(
        rows=5,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.32, 0.17, 0.17, 0.17, 0.17],
        subplot_titles=(
            f"{ticker} — Giá đóng cửa",
            "RSI (14)",
            "MFI (14)",
            "CMF (20)",
            "ADX (14) & +DI / −DI",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=x,
            y=df["close"],
            name="Giá đóng",
            mode="lines",
            line={"color": "#2563eb", "width": 2.2},
        ),
        row=1,
        col=1,
    )

    add_warmup_line(fig, x, df["rsi_14"], "RSI 14", "#7c3aed", row=2, reliable_after=45)
    add_zone_lines(fig, RSI_OVERSOLD, RSI_OVERBOUGHT, row=2)

    fig.add_trace(
        go.Scatter(
            x=x,
            y=df["mfi_14"],
            name="MFI 14",
            mode="lines",
            line={"color": "#0891b2", "width": 1.8},
        ),
        row=3,
        col=1,
    )
    add_zone_lines(fig, MFI_OVERSOLD, MFI_OVERBOUGHT, row=3)

    cmf_colors = [
        "#16a34a" if (pd.notna(v) and v >= 0) else "#dc2626" for v in df["cmf_20"]
    ]
    fig.add_trace(
        go.Bar(x=x, y=df["cmf_20"], name="CMF 20", marker_color=cmf_colors),
        row=4,
        col=1,
    )
    for level in (CMF_OUTFLOW, CMF_INFLOW):
        fig.add_hline(
            y=level,
            line_dash="dot",
            line_color="#64748b",
            line_width=1,
            row=4,
            col=1,
        )

    add_warmup_line(fig, x, df["adx_14"], "ADX 14", "#0f172a", row=5, reliable_after=70)
    add_warmup_line(fig, x, df["plus_di_14"], "+DI", "#16a34a", row=5, reliable_after=45)
    add_warmup_line(fig, x, df["minus_di_14"], "-DI", "#dc2626", row=5, reliable_after=45)
    add_zone_lines(fig, ADX_WEAK, ADX_STRONG, row=5)

    all_bdays = pd.bdate_range(df["trading_date"].min(), df["trading_date"].max())
    actual_dates = set(pd.to_datetime(df["trading_date"]))
    holidays = [d.strftime("%Y-%m-%d") for d in all_bdays if d not in actual_dates]

    rangebreaks = [{"bounds": ["sat", "mon"]}]
    if holidays:
        rangebreaks.append({"values": holidays})

    fig.update_xaxes(rangebreaks=rangebreaks, type="date")
    fig.update_layout(
        height=920,
        margin={"l": 55, "r": 25, "t": 45, "b": 35},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        template="plotly_white",
    )
    return fig


def fmt(val, digits=2):
    return "—" if pd.isna(val) else f"{val:.{digits}f}"


def build_page(df: pd.DataFrame) -> str:
    df = df.sort_values(["ticker", "trading_date"]).reset_index(drop=True)
    df["adx_3_ago"] = df.groupby("ticker")["adx_14"].shift(3)

    figs_parts = []
    options_parts = []
    for ticker, group in df.groupby("ticker", sort=True):
        safe_t = html.escape(str(ticker))
        fig_json = build_figure(group).to_json().replace("</", "<\\/")
        figs_parts.append(f'"{safe_t}": {fig_json}')
        options_parts.append(f'<option value="{safe_t}">{safe_t}</option>')

    latest = df.groupby("ticker", sort=True).tail(1)
    rows_parts = []
    for row in latest.itertuples(index=False):
        safe_t = html.escape(str(row.ticker))
        arrow = ""
        if pd.notna(row.adx_14) and pd.notna(row.adx_3_ago):
            if row.adx_14 > row.adx_3_ago:
                arrow = " ↑"
            elif row.adx_14 < row.adx_3_ago:
                arrow = " ↓"

        rows_parts.append(
            f'<tr data-ticker="{safe_t}" onclick="show(\'{safe_t}\')">'
            f"<td><strong>{safe_t}</strong></td>"
            f"<td>{html.escape(str(row.trading_date))}</td>"
            f"<td>{fmt(row.close)}</td>"
            f"<td>{fmt(row.rsi_14)}</td>"
            f'<td class="lbl">{html.escape(str(row.rsi_label or ""))}</td>'
            f"<td>{fmt(row.mfi_14)}</td>"
            f'<td class="lbl">{html.escape(str(row.mfi_label or ""))}</td>'
            f"<td>{fmt(row.cmf_20, 3)}</td>"
            f'<td class="lbl">{html.escape(str(row.cmf_label or ""))}</td>'
            f"<td>{fmt(row.adx_14)}{arrow}</td>"
            f'<td class="lbl">{html.escape(str(row.adx_label or ""))}</td>'
            f"</tr>"
        )

    updated_str = datetime.now(VN_TZ).strftime("%Y-%m-%d %H:%M (Giờ VN)")
    html_out = PAGE
    html_out = html_out.replace("__PLOTLY_SRC__", PLOTLY_CDN)
    html_out = html_out.replace("__UPDATED__", html.escape(updated_str))
    html_out = html_out.replace("__OPTIONS__", "\n".join(options_parts))
    html_out = html_out.replace("__ROWS__", "\n".join(rows_parts))
    html_out = html_out.replace("__FIGS__", "{\n" + ",\n".join(figs_parts) + "\n}")
    return html_out


def run():
    engine = make_engine()
    with engine.connect() as conn:
        df = pd.read_sql(
            text("SELECT * FROM indicators ORDER BY ticker, trading_date"), conn
        )

    if df.empty:
        print("LỖI: Bảng indicators trống, không thể vẽ biểu đồ.")
        sys.exit(1)

    os.makedirs("site", exist_ok=True)
    out_path = os.path.join("site", "index.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(build_page(df))

    print(f"Đã xuất trang web biểu đồ thành công tại: {out_path}")


if __name__ == "__main__":
    run()
