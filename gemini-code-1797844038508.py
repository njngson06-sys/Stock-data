"""QuantPulse VN — Luồng cảnh báo real-time WebSocket (tách riêng khỏi EOD main.yml)."""

from __future__ import annotations

import asyncio
import html
import json
import os
import pathlib
import sys
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import pandas as pd
from sqlalchemy import text

from config import WATCH_LIST, make_engine
from notify import send_telegram

VN_TZ = timezone(timedelta(hours=7))
STATE_FILE = pathlib.Path("rt_alert_state.json")

# Cấu hình qua biến môi trường
ALERT_COOLDOWN_SEC = int(os.environ.get("RT_COOLDOWN_SEC", "1800"))   # 30 phút / (mã, tín hiệu)
FLUSH_INTERVAL_SEC = float(os.environ.get("RT_FLUSH_SEC", "5"))       # Gom tin gửi mỗi 5 giây
VOL_PACE_RATIO = float(os.environ.get("RT_VOL_PACE_RATIO", "2.0"))    # KL dự phóng >= 2x TB20P
MIN_ELAPSED_MIN = int(os.environ.get("RT_MIN_ELAPSED_MIN", "15"))     # Bỏ cảnh báo KL 15p đầu
PCT_JUMP_THRESHOLD = float(os.environ.get("RT_PCT_JUMP", "3.0"))      # Biến động >= 3% so với TC


@dataclass
class Tick:
    ticker: str
    price: float               # VND hoặc nghìn VND (tự chuẩn hóa trong normalize_price)
    ref_price: float = 0.0     # Giá tham chiếu (0 = dùng close phiên trước từ Neon)
    total_vol: int = 0         # Tổng KL khớp lũy kế (phải quy đổi ra CỔ PHIẾU, không phải lô 10/100)
    total_val_bn: float = 0.0  # Tổng GTGD lũy kế (tỷ VND; 0 = tự ước từ price * total_vol)
    source: str = "ws"


@dataclass
class TickerRef:
    close_prev: float
    ma20: float | None = None
    support_20d: float | None = None
    resistance_20d: float | None = None
    stop_loss_atr: float | None = None
    target_atr: float | None = None
    avg_val_20d: float | None = None  # tỷ VND
    composite_score: int | None = None


@dataclass
class AlertEngine:
    refs: dict[str, TickerRef]
    cooldown_sec: int = ALERT_COOLDOWN_SEC
    state_path: pathlib.Path = STATE_FILE
    today_key: str = field(default_factory=lambda: datetime.now(VN_TZ).strftime("%Y-%m-%d"))
    sent_ts: dict[str, float] = field(default_factory=dict)
    pending: list[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self):
        self._load_state()

    def _roll_day_if_needed(self):
        cur = datetime.now(VN_TZ).strftime("%Y-%m-%d")
        if cur != self.today_key:
            self.today_key = cur
            self.sent_ts.clear()
            self._save_state()

    def _load_state(self):
        if not self.state_path.is_file():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            if data.get("date") == self.today_key:
                self.sent_ts = {str(k): float(v) for k, v in data.get("sent_ts", {}).items()}
        except Exception:
            self.sent_ts = {}

    def _save_state(self):
        try:
            self.state_path.write_text(
                json.dumps({"date": self.today_key, "sent_ts": self.sent_ts}, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            pass

    def update_refs(self, new_refs: dict[str, TickerRef]):
        with self._lock:
            self.refs = new_refs

    @staticmethod
    def normalize_price(raw_price: float, ref_close_k: float) -> float:
        """Chuẩn hóa giá về đơn vị nghìn VND (khớp bảng `indicators` V4.0)."""
        if raw_price <= 0:
            return 0.0
        if ref_close_k > 0 and raw_price > ref_close_k * 20:
            return raw_price / 1000.0
        if ref_close_k <= 0 and raw_price > 1000:
            return raw_price / 1000.0
        return raw_price

    @staticmethod
    def session_elapsed_fraction(now_vn: datetime) -> float:
        """Ước lượng tuyến tính tiến độ phiên (sáng 09:00-11:30, chiều 13:00-14:45)."""
        hm = now_vn.hour * 60 + now_vn.minute
        if hm < 9 * 60:
            return 0.0
        if hm <= 11 * 60 + 30:
            elapsed = hm - 9 * 60
        elif hm < 13 * 60:
            elapsed = 150
        elif hm <= 14 * 60 + 45:
            elapsed = 150 + (hm - 13 * 60)
        else:
            elapsed = 255
        return min(max(elapsed / 255.0, 0.0), 1.0)

    def _can_fire(self, ticker: str, rule: str, now_ts: float) -> bool:
        key = f"{ticker}:{rule}"
        last = self.sent_ts.get(key)
        if last is not None and (now_ts - last) < self.cooldown_sec:
            return False
        self.sent_ts[key] = now_ts
        return True

    def on_tick(self, tick: Tick, now_vn: datetime | None = None) -> list[str]:
        now_vn = now_vn or datetime.now(VN_TZ)
        now_ts = now_vn.timestamp()
        tk = tick.ticker.upper().strip()

        with self._lock:
            self._roll_day_if_needed()
            ref = self.refs.get(tk)
            if not ref:
                return []

            price_k = self.normalize_price(tick.price, ref.close_prev)
            base_k = (
                self.normalize_price(tick.ref_price, ref.close_prev)
                if tick.ref_price > 0
                else ref.close_prev
            )
            if price_k <= 0 or base_k <= 0:
                return []

            pct = (price_k / base_k - 1.0) * 100.0
            val_bn = (
                tick.total_val_bn
                if tick.total_val_bn > 0
                else (price_k * tick.total_vol / 1e6)
            )
            fired: list[str] = []

            if ref.resistance_20d and price_k > ref.resistance_20d and self._can_fire(tk, "BREAK_RES20", now_ts):
                fired.append(
                    f"🚀 <b>{html.escape(tk)}</b> vượt KC20 ({ref.resistance_20d:.2f}) → "
                    f"<b>{price_k:.2f}</b> ({pct:+.2f}%)"
                )

            if ref.target_atr and price_k >= ref.target_atr and self._can_fire(tk, "HIT_TARGET", now_ts):
                fired.append(
                    f"🎯 <b>{html.escape(tk)}</b> chạm Target ({ref.target_atr:.2f}) → "
                    f"<b>{price_k:.2f}</b> ({pct:+.2f}%)"
                )

            if ref.stop_loss_atr and price_k <= ref.stop_loss_atr and self._can_fire(tk, "HIT_SL", now_ts):
                fired.append(
                    f"🛑 <b>{html.escape(tk)}</b> thủng SL ({ref.stop_loss_atr:.2f}) → "
                    f"<b>{price_k:.2f}</b> ({pct:+.2f}%)"
                )

            if abs(pct) >= PCT_JUMP_THRESHOLD:
                rule = "JUMP_UP" if pct > 0 else "JUMP_DN"
                if self._can_fire(tk, rule, now_ts):
                    icon = "📈" if pct > 0 else "📉"
                    fired.append(
                        f"{icon} <b>{html.escape(tk)}</b> biến động mạnh: "
                        f"<b>{price_k:.2f}</b> ({pct:+.2f}%)"
                    )

            frac = self.session_elapsed_fraction(now_vn)
            if (
                ref.avg_val_20d
                and ref.avg_val_20d >= 5.0
                and val_bn > 0
                and (frac * 255.0) >= MIN_ELAPSED_MIN
            ):
                pace = (val_bn / max(frac, 0.05)) / ref.avg_val_20d
                if pace >= VOL_PACE_RATIO and self._can_fire(tk, "VOL_SURGE", now_ts):
                    fired.append(
                        f"🔥 <b>{html.escape(tk)}</b> thanh khoản đột biến: lũy kế {val_bn:.1f} tỷ "
                        f"(dự phóng <b>{pace:.1f}x</b> TB20P) · giá <b>{price_k:.2f}</b> ({pct:+.2f}%)"
                    )

            if fired:
                self.pending.extend(fired)
                self._save_state()
            return fired

    def drain_message(self) -> str:
        with self._lock:
            if not self.pending:
                return ""
            batch = self.pending[:20]
            self.pending = self.pending[20:]
        ts_str = datetime.now(VN_TZ).strftime("%H:%M:%S")
        return f"⚡ <b>QuantPulse Realtime ({ts_str})</b>\n" + "\n".join(batch)


def load_watchlist_refs(tickers: list[str]) -> dict[str, TickerRef]:
    """Đọc 1 lần bộ mốc tham chiếu mới nhất từ bảng `indicators` trên Neon."""
    engine = make_engine()
    query = text(
        """
        SELECT i.ticker, i.close, i.ma20, i.support_20d, i.resistance_20d,
               i.stop_loss_atr, i.target_atr, i.avg_val_20d, i.composite_score
        FROM indicators i
        JOIN (
            SELECT ticker, MAX(trading_date) AS max_d
            FROM indicators
            WHERE ticker = ANY(:tickers)
            GROUP BY ticker
        ) m ON i.ticker = m.ticker AND i.trading_date = m.max_d
        """
    )
    with engine.connect() as conn:
        df = pd.read_sql(query, conn, params={"tickers": [t.upper() for t in tickers]})

    def _opt(val):
        return None if val is None or pd.isna(val) else float(val)

    refs: dict[str, TickerRef] = {}
    for _, r in df.iterrows():
        c = _opt(r["close"])
        if not c or c <= 0:
            continue
        refs[str(r["ticker"]).upper()] = TickerRef(
            close_prev=c,
            ma20=_opt(r["ma20"]),
            support_20d=_opt(r["support_20d"]),
            resistance_20d=_opt(r["resistance_20d"]),
            stop_loss_atr=_opt(r["stop_loss_atr"]),
            target_atr=_opt(r["target_atr"]),
            avg_val_20d=_opt(r["avg_val_20d"]),
            composite_score=None if pd.isna(r["composite_score"]) else int(r["composite_score"]),
        )
    return refs


def in_trading_window(now_vn: datetime) -> bool:
    if now_vn.weekday() >= 5:
        return False
    hm = now_vn.hour * 60 + now_vn.minute
    return (8 * 60 + 55 <= hm <= 11 * 60 + 35) or (12 * 60 + 55 <= hm <= 15 * 60 + 5)


async def stream_ticks(tickers: list[str], on_tick_cb):
    """
    Thay thân hàm này bằng SDK/WebSocket chính thức của CTCK bạn đăng ký.
    Mỗi khi nhận 1 bản tin khớp lệnh, gọi:
        on_tick_cb(Tick(ticker=..., price=..., ref_price=..., total_vol=...))
    """
    raise NotImplementedError(
        "Cần gắn adapter WebSocket chính thức của CTCK / nhà cung cấp dữ liệu."
    )


async def _flush_loop(engine: AlertEngine, token: str, chat_id: str):
    while True:
        await asyncio.sleep(FLUSH_INTERVAL_SEC)
        msg = engine.drain_message()
        if msg:
            await asyncio.to_thread(send_telegram, token, chat_id, msg)


async def run_forever(tickers: list[str]):
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("LỖI: Thiếu TELEGRAM_BOT_TOKEN hoặc TELEGRAM_CHAT_ID.")
        sys.exit(1)

    refs = load_watchlist_refs(tickers)
    print(f"[RT] Đã nạp {len(refs)}/{len(tickers)} mã tham chiếu từ Neon.")
    engine = AlertEngine(refs=refs)
    loaded_day = datetime.now(VN_TZ).strftime("%Y-%m-%d")
    backoff = 2.0

    flush_task = asyncio.create_task(_flush_loop(engine, token, chat_id))
    try:
        while True:
            now_vn = datetime.now(VN_TZ)
            day_key = now_vn.strftime("%Y-%m-%d")
            if day_key != loaded_day and in_trading_window(now_vn):
                engine.update_refs(load_watchlist_refs(tickers))
                loaded_day = day_key
                print(f"[RT] Làm mới mốc tham chiếu ngày {day_key}: {len(engine.refs)} mã.")

            if not in_trading_window(now_vn):
                await asyncio.sleep(30)
                continue

            try:
                await stream_ticks(tickers, engine.on_tick)
                backoff = 2.0
            except NotImplementedError:
                raise
            except Exception as exc:
                print(f"[RT] Mất kết nối WS ({exc}), thử lại sau {backoff:.0f}s...")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2.0, 60.0)
    finally:
        flush_task.cancel()


if __name__ == "__main__":
    raw = os.environ.get("RT_WATCHLIST", "").strip()
    wl = [x.strip().upper() for x in raw.split(",") if x.strip()] if raw else WATCH_LIST[:30]
    asyncio.run(run_forever(wl))