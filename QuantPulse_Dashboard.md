---
type: dataview-dashboard
tags: [chung-khoan, quantpulse, dashboard]
---

# QuantPulse VN V4.0 — Bảng điều khiển Obsidian

> Mở thư mục `obsidian_vault/` (hoặc đồng bộ qua **Obsidian Git**) và cài plugin **Dataview**. Nếu mở trực tiếp `obsidian_vault/` làm root Vault, đổi `"obsidian_vault/daily"` -> `"daily"` và `"obsidian_vault/tickers"` -> `"tickers"`.

## 1. Báo cáo thị trường 10 phiên gần nhất

```dataview
TABLE date AS "Ngày", vni_close AS "VN-INDEX", vni_pct_1d AS "1P%", breadth_ma20_pct AS ">MA20%", foreign_net_total_bn AS "Ngoại (tỷ)", prop_net_total_bn AS "Tự doanh (tỷ)", breakout_count AS "Breakout", regime_label AS "Chế độ"
FROM "obsidian_vault/daily"
WHERE type = "daily-market-report"
SORT date DESC
LIMIT 10
```

## 2. Top 20 Cổ phiếu Composite cao nhất (GTGD 20P >= 10 tỷ)

```dataview
TABLE exchange AS "Sàn", sector AS "Ngành", close AS "Giá", pct_1d AS "1P%", avg_val_20d AS "GTGD 20P", pe AS "P/E", roe AS "ROE%", foreign_net_5d_bn AS "Ngoại 5P", composite_score AS "Composite", composite_badge AS "Nhãn"
FROM "obsidian_vault/tickers"
WHERE type = "stock-note" AND avg_val_20d >= 10
SORT composite_score DESC, foreign_net_5d_bn DESC
LIMIT 20
```

## 3. Mã có mẫu hình Breakout KL

```dataview
TABLE exchange AS "Sàn", close AS "Giá", vol_ratio AS "KL/TB20", rsi_14 AS "RSI", foreign_net_5d_bn AS "Ngoại 5P", composite_score AS "Composite", patterns AS "Mẫu hình"
FROM "obsidian_vault/tickers"
WHERE type = "stock-note" AND contains(string(patterns), "Breakout KL")
SORT composite_score DESC
LIMIT 20
```

## 4. Mã quá bán (RSI <= 30) & ROE >= 12%

```dataview
TABLE exchange AS "Sàn", sector AS "Ngành", close AS "Giá", rsi_14 AS "RSI", pe AS "P/E", roe AS "ROE%", fundamental_score AS "Điểm CB", composite_score AS "Composite"
FROM "obsidian_vault/tickers"
WHERE type = "stock-note" AND rsi_14 <= 30 AND roe >= 12
SORT rsi_14 ASC
LIMIT 20
```

## 5. Khối ngoại gom ròng 5 phiên mạnh nhất

```dataview
TABLE exchange AS "Sàn", sector AS "Ngành", close AS "Giá", foreign_net_5d_bn AS "Ngoại 5P", prop_net_5d_bn AS "Tự doanh 5P", cmf_20 AS "CMF", composite_score AS "Composite"
FROM "obsidian_vault/tickers"
WHERE type = "stock-note" AND foreign_net_5d_bn > 0
SORT foreign_net_5d_bn DESC
LIMIT 20
```
