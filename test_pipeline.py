import json
import os
import re
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import charts
import config
import indicators
import notify
import scraper


def _make_synthetic_ohlcv(n=250, ticker="FPT", seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-11-01", periods=n).strftime("%Y-%m-%d")
    rets = rng.normal(0.0012, 0.018, size=n)
    close = 100.0 * np.cumprod(1.0 + rets)
    open_ = np.r_[close[0], close[:-1] * (1 + rng.normal(0, 0.003, size=n - 1))]
    high = np.maximum(open_, close) * (1 + rng.uniform(0.001, 0.02, size=n))
    low = np.minimum(open_, close) * (1 - rng.uniform(0.001, 0.02, size=n))
    vol = rng.integers(500_000, 3_000_000, size=n)
    return pd.DataFrame(
        {
            "ticker": ticker,
            "trading_date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": vol,
            "source": "vndirect",
        }
    )


def _make_benchmark(n=250, symbol="VNINDEX", seed=9):
    vni = _make_synthetic_ohlcv(n, symbol, seed=seed)
    vni["symbol"] = symbol
    vni["trading_date_str"] = vni["trading_date"]
    vni["vni_close"] = vni["close"]
    vni["vni_pct_1d"] = vni["close"].pct_change(1) * 100
    vni["vni_pct_20d"] = vni["close"].pct_change(20) * 100
    vni["vni_pct_60d"] = vni["close"].pct_change(60) * 100
    return vni


class TestConfig(unittest.TestCase):
    def test_watchlist_sectors_and_benchmarks(self):
        self.assertEqual(len(config.WATCH_LIST), len(set(config.WATCH_LIST)))
        missing = [t for t in config.WATCH_LIST if t not in config.SECTOR_MAP]
        self.assertEqual(missing, [], f"Thiếu phân ngành: {missing}")
        self.assertGreaterEqual(config.KEEP_SESSIONS, 200)
        for bm in ("VNINDEX", "VN30", "HNXINDEX", "UPCOMINDEX"):
            self.assertIn(bm, config.BENCHMARKS)

    def test_sector_normalization(self):
        self.assertEqual(config.get_sector("FPT", "Bất cứ"), "Công nghệ & VT")
        self.assertEqual(config.get_sector("XYZ", "Ngân hàng thương mại"), "Ngân hàng")
        self.assertEqual(config.get_sector("ZZZ", ""), "Khác")

    def test_database_url_priority(self):
        with patch.dict(os.environ, {"NEON_DATABASE_URL": "postgres://u:p@h/db", "DATABASE_URL": "postgresql://other"}, clear=True):
            self.assertEqual(config.get_database_url(), "postgresql://u:p@h/db")
        with patch.dict(os.environ, {"DATABASE_URL": "postgres://fallback/db"}, clear=True):
            self.assertEqual(config.get_database_url(), "postgresql://fallback/db")


class TestScraper(unittest.TestCase):
    def test_clean_html(self):
        out = scraper.clean_html("&lt;b&gt;HPG&lt;/b&gt; &amp;amp; VNM  ")
        self.assertEqual(out, "HPG & VNM")

    def test_ticker_disambiguation(self):
        wset = set(config.WATCH_LIST)
        self.assertEqual(scraper.extract_tickers("Lãi 500 tỷ VND", "Tăng mạnh", wset), set())
        self.assertIn("VND", scraper.extract_tickers("VNDirect (VND) tăng trần", "", wset))
        self.assertEqual(scraper.extract_tickers("Giá gas tăng cao", "", wset), set())
        self.assertIn("GAS", scraper.extract_tickers("PV Gas (GAS) báo lãi", "", wset))
        self.assertEqual(scraper.extract_tickers("cổ phiếu nam kim", "mã hpg", wset), set())
        self.assertIn("HPG", scraper.extract_tickers("Cổ phiếu HPG hút dòng tiền", "", wset))

    def test_sentiment_negation(self):
        self.assertEqual(scraper.classify_sentiment("Cổ phiếu không còn giảm sâu"), "Tích cực")
        self.assertEqual(scraper.classify_sentiment("Lợi nhuận chưa tăng trưởng mạnh"), "Tiêu cực")
        self.assertEqual(scraper.classify_sentiment("HPG báo lãi kỷ lục, mua ròng"), "Tích cực")

    def test_sanitize_ohlcv(self):
        raw = pd.DataFrame({
            "trading_date": ["2026-01-02", "2026-01-01", "2026-01-03"],
            "open": [10.0, 0.0, 11.0],
            "high": [9.0, 10.0, 10.0],
            "low": [12.0, -1.0, 15.0],
            "close": [10.5, 9.5, 0.0],
            "volume": [1000, -5, 500],
        })
        df = scraper.sanitize_ohlcv(raw)
        self.assertEqual(len(df), 2)
        self.assertTrue((df["high"] >= df[["open", "close"]].max(axis=1)).all())
        self.assertTrue((df["low"] <= df[["open", "close"]].min(axis=1)).all())
        self.assertTrue((df["volume"] >= 0).all())

    def test_normalize_exchange(self):
        self.assertEqual(scraper._normalize_exchange("HSX"), "HOSE")
        self.assertEqual(scraper._normalize_exchange("hose"), "HOSE")
        self.assertEqual(scraper._normalize_exchange("HNX"), "HNX")
        self.assertEqual(scraper._normalize_exchange("UPCoM"), "UPCOM")


class TestIndicators(unittest.TestCase):
    def test_math_invariants(self):
        df = _make_synthetic_ohlcv(250, "HPG")
        flat = pd.Series([10.0] * 40)
        rsi_flat = indicators.calc_rsi(flat).dropna()
        self.assertTrue((rsi_flat == 50.0).all())

        rsi = indicators.calc_rsi(df["close"]).dropna()
        mfi = indicators.calc_mfi(df["high"], df["low"], df["close"], df["volume"]).dropna()
        cmf = indicators.calc_cmf(df["high"], df["low"], df["close"], df["volume"]).dropna()
        adx, _, _ = indicators.calc_adx(df["high"], df["low"], df["close"])
        adx = adx.dropna()

        self.assertTrue(((rsi >= 0) & (rsi <= 100)).all())
        self.assertTrue(((mfi >= 0) & (mfi <= 100)).all())
        self.assertTrue(((cmf >= -1) & (cmf <= 1)).all())
        self.assertTrue(((adx >= 0) & (adx <= 100)).all())

    def test_process_ticker_scores_summary_and_backtest(self):
        px = _make_synthetic_ohlcv(250, "FPT", seed=7)
        vni = _make_benchmark(250, "VNINDEX", seed=9)
        meta = {"exchange": "HOSE", "company_name": "CTCP FPT", "sector": "Công nghệ & VT"}
        fund_row = {
            "pe": 18.5, "pb": 4.2, "eps": 5200.0, "roe": 24.0, "roa": 12.0,
            "market_cap": 150000.0, "rev_growth_yoy": 18.0, "profit_growth_yoy": 22.0,
            "debt_to_equity": 0.45, "dividend_yield": 2.0,
        }
        flow_df = pd.DataFrame({
            "trading_date": px["trading_date"].tail(20).values,
            "foreign_net_val": np.full(20, 15e9),
            "foreign_net_val_5d": np.full(20, 75e9),
            "foreign_net_val_20d": np.full(20, 300e9),
            "foreign_room_pct": np.full(20, 4.5),
            "prop_net_val": np.full(20, 5e9),
            "prop_net_val_5d": np.full(20, 25e9),
        })

        res = indicators.process_ticker("FPT", px, vni, meta=meta, fund_row=fund_row, flow_ticker_df=flow_df)
        self.assertEqual(len(res), 250)
        pillar_sum = res["score_trend"] + res["score_momentum"] + res["score_flow"] + res["score_rs"]
        self.assertTrue((pillar_sum == res["quant_score"]).all())
        last = res.iloc[-1]
        self.assertLess(last["stop_loss_atr"], last["close"])
        self.assertGreater(last["target_atr"], last["close"])
        self.assertIsNotNone(last["composite_score"])
        self.assertGreaterEqual(last["composite_score"], 0)
        self.assertLessEqual(last["composite_score"], 100)
        self.assertTrue(bool(last["composite_badge"]))

        summary = indicators.build_market_daily_summary(res, vni)
        self.assertFalse(summary.empty)
        for col in ("hose_count", "hnx_count", "upcom_count", "foreign_net_total_bn", "prop_net_total_bn"):
            self.assertIn(col, summary.columns)

        bt = indicators.compute_backtest_table(res)
        self.assertEqual(len(bt), 5)


class TestChartsAndNotify(unittest.TestCase):
    def test_shard_key(self):
        self.assertEqual(charts.shard_key_for_ticker("fpt"), "F")
        self.assertEqual(charts.shard_key_for_ticker("999"), "0")

    def test_html_xss_shards_obsidian_and_notify(self):
        px = _make_synthetic_ohlcv(120, "FPT", seed=3)
        vni = _make_benchmark(120, "VNINDEX", seed=5)
        universe = pd.DataFrame([{
            "ticker": "FPT", "exchange": "HOSE",
            "company_name": "CTCP FPT", "sector": "Công nghệ & VT",
        }])
        ind = indicators.process_ticker(
            "FPT", px, vni,
            meta=universe.iloc[0].to_dict(),
            fund_row={"pe": 19.0, "roe": 23.0, "pb": 4.0, "eps": 5000.0},
        )
        summary = indicators.build_market_daily_summary(ind, vni)
        bt = indicators.compute_backtest_table(ind)
        news = pd.DataFrame([
            {
                "ticker": "MARKET",
                "title": "Tin kiểm thử </script><script>alert(1)</script>",
                "summary": "Nội dung & ký tự <test>",
                "url": "https://example.com/news",
                "source": "CafeF",
                "published_at": "2026-12-17 10:00",
                "sentiment": "Tích cực",
            },
            {
                "ticker": "FPT",
                "title": "FPT ký hợp đồng AI mới",
                "summary": "Tin riêng FPT",
                "url": "https://example.com/fpt",
                "source": "Vietstock",
                "published_at": "2026-12-17 11:00",
                "sentiment": "Tích cực",
            },
        ])

        # Kiểm tra chế độ inline_limit=0 để nhánh xuất JSON shard được test đầy đủ
        payload, shards = charts.build_payload_and_shards(
            px, ind, vni, summary, bt, news, universe_df=universe, inline_limit=0
        )
        self.assertIn("F", shards)
        self.assertIn("FPT", shards["F"])
        self.assertEqual(payload["health"]["total_tickers"], 1)
        self.assertEqual(payload["health"]["inline_charts"], 0)
        self.assertEqual(payload["health"]["shard_count"], 1)
        inline_payload, inline_shards = charts.build_payload_and_shards(
            px, ind, vni, summary, bt, news, universe_df=universe, inline_limit=1
        )
        self.assertEqual(inline_payload["inline_tickers"], ["FPT"])
        self.assertIn("FPT", inline_payload["series"])
        self.assertEqual(inline_shards, {})

        html_out = charts.build_page(payload)
        for token in ("__PAYLOAD_JSON__", "__VERSION__", "__UPDATED__", "__PLOTLY_CDN__"):
            self.assertNotIn(token, html_out)
        self.assertNotIn("</script><script>alert(1)", html_out)

        m = re.search(r"const DATA = (.*?);\nlet currentTicker", html_out, flags=re.S)
        self.assertIsNotNone(m)
        parsed = json.loads(m.group(1))
        self.assertIn("FPT", parsed["insights"])

        with tempfile.TemporaryDirectory() as tmp:
            site_dir = os.path.join(tmp, "site")
            vault_dir = os.path.join(tmp, "obsidian_vault")
            stats = charts.write_outputs(payload, shards, site_dir=site_dir, vault_dir=vault_dir)
            self.assertTrue(os.path.exists(stats["index_html"]))
            self.assertTrue(os.path.exists(stats["signals_csv"]))
            self.assertTrue(os.path.exists(stats["daily_report_md"]))
            self.assertTrue(os.path.exists(stats["vault_daily_md"]))
            fpt_md = os.path.join(vault_dir, "tickers", "FPT.md")
            self.assertTrue(os.path.exists(fpt_md))
            self.assertTrue(os.path.exists(os.path.join(site_dir, "data", "s", "F.json")))

            # Verify user notes preservation on rewrite
            txt = open(fpt_md, encoding="utf-8").read()
            custom_note = "Luận điểm riêng: giữ dài hạn FPT."
            txt = txt.replace(
                "_Viết luận điểm đầu tư, vùng giải ngân và cảnh báo cá nhân của bạn tại đây._",
                custom_note,
            )
            open(fpt_md, "w", encoding="utf-8").write(txt)
            charts.write_outputs(payload, shards, site_dir=site_dir, vault_dir=vault_dir)
            txt2 = open(fpt_md, encoding="utf-8").read()
            self.assertIn(custom_note, txt2)

        latest = ind.tail(1)
        msg = notify.build_telegram_message(
            latest, summary.iloc[-1].to_dict(), news, "https://example.com"
        )
        self.assertLessEqual(len(msg), config.TELEGRAM_MAX_LEN)
        self.assertIn("&lt;/script&gt;", msg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
