"""
Live market session — Kite WebSocket tick-to-candle aggregation.

Option 3 data architecture (zero intraday historical API calls):

  1. Startup ~09:10 IST
     - fetch_15min_kite / fetch_5min_kite for each stock (~30 API calls total)
     - resolve instrument tokens
     - connect KiteTicker WebSocket

  2. During market hours (09:15–15:30)
     - WebSocket delivers ticks → CandleBuilder aggregates into OHLCV
     - On 5-min close  → append candle, run Level 2 scan, tick expiry
     - On 15-min close → also run Level 1 scan

  3. Telegram messages queued and flushed after each processing batch.

Credit usage: ~30 historical API credits at startup; zero after that.
"""

import logging
import queue
import threading
from datetime import datetime

import pandas as pd
import pytz

from config import ALERT_CUTOFF, ALERT_START, RSI_PERIOD_5MIN
from src.alert_level1 import _alert_key, _parse_hhmm, _scan_ticker, save_state, load_state
from src.alert_level2 import scan_level2
from src.expiry_manager import tick_expiry
from src.kite_data import fetch_15min_kite, fetch_5min_kite, get_instrument_token
from src.rsi import calculate_rsi
from src.telegram_bot import (
    flush_queue,
    format_exit_alert,
    format_expiry_alert,
    format_level1_alert,
    format_level2_alert,
    queue_message,
)
from src.vwap import calculate_vwap

IST = pytz.timezone("Asia/Kolkata")
logger = logging.getLogger(__name__)

# (ticker, candle_start_ts, ohlcv_dict, interval_minutes)
_CandleEvent = tuple[str, pd.Timestamp, dict, int]


# ---------------------------------------------------------------------------
# CandleBuilder
# ---------------------------------------------------------------------------

class CandleBuilder:
    """
    Aggregates Kite WebSocket ticks into OHLCV candles.

    Thread-safe: add_tick() is called from the WebSocket callback thread;
    flush_all() and the internal queue push are protected by a lock.
    Completed candles are pushed to the provided queue for consumption on
    the main thread.

    Volume is tracked via cumulative day-volume deltas. The first tick for
    each instrument only initialises state (no volume attributed) to avoid
    incorrectly booking the entire pre-connection day volume to one candle.
    """

    def __init__(
        self,
        interval_minutes: int,
        completed_queue: "queue.Queue[_CandleEvent]",
        token_to_ticker: dict[int, str],
    ):
        self.interval_minutes = interval_minutes
        self._queue            = completed_queue
        self._token_to_ticker  = token_to_ticker
        self._lock             = threading.Lock()

        self._candle_ts:     dict[int, pd.Timestamp] = {}
        self._open:          dict[int, float]         = {}
        self._high:          dict[int, float]         = {}
        self._low:           dict[int, float]         = {}
        self._close:         dict[int, float]         = {}
        self._volume:        dict[int, int]           = {}
        self._last_cum_vol:  dict[int, int]           = {}  # for delta calc

    # ------------------------------------------------------------------

    def _floor_ts(self, ts: pd.Timestamp) -> pd.Timestamp:
        """Floor a timestamp to the nearest interval boundary."""
        total_min = ts.hour * 60 + ts.minute
        floored   = (total_min // self.interval_minutes) * self.interval_minutes
        return ts.replace(
            hour=floored // 60, minute=floored % 60,
            second=0, microsecond=0,
        )

    def _push_candle(self, token: int) -> None:
        """Push the current open candle for token onto the queue. Caller holds lock."""
        ticker = self._token_to_ticker.get(token, str(token))
        self._queue.put((
            ticker,
            self._candle_ts[token],
            {
                "Open":   self._open[token],
                "High":   self._high[token],
                "Low":    self._low[token],
                "Close":  self._close[token],
                "Volume": float(self._volume[token]),
            },
            self.interval_minutes,
        ))

    def add_tick(
        self,
        token: int,
        price: float,
        volume_cumulative: int,
        timestamp: pd.Timestamp,
    ) -> None:
        """
        Process one tick update from the WebSocket.

        Parameters
        ----------
        token              : Kite instrument token
        price              : last_price from tick
        volume_cumulative  : volume_traded (cumulative since market open)
        timestamp          : tick receive time (IST)
        """
        candle_ts = self._floor_ts(timestamp)

        with self._lock:
            # Volume delta: skip for first tick to avoid day-so-far spike
            if token not in self._last_cum_vol:
                tick_vol = 0
            else:
                tick_vol = max(0, volume_cumulative - self._last_cum_vol[token])
            self._last_cum_vol[token] = volume_cumulative

            if token not in self._candle_ts:
                # First tick — initialise candle
                self._candle_ts[token] = candle_ts
                self._open[token]      = price
                self._high[token]      = price
                self._low[token]       = price
                self._close[token]     = price
                self._volume[token]    = tick_vol

            elif candle_ts > self._candle_ts[token]:
                # New candle interval — flush the completed one
                self._push_candle(token)
                self._candle_ts[token] = candle_ts
                self._open[token]      = price
                self._high[token]      = price
                self._low[token]       = price
                self._close[token]     = price
                self._volume[token]    = tick_vol

            else:
                # Same candle — update running OHLCV
                self._high[token]   = max(self._high[token], price)
                self._low[token]    = min(self._low[token], price)
                self._close[token]  = price
                self._volume[token] += tick_vol

    def flush_all(self) -> None:
        """Force-complete all open candles (call at market close or shutdown)."""
        with self._lock:
            for token in list(self._candle_ts.keys()):
                self._push_candle(token)
                del self._candle_ts[token]
                del self._open[token]
                del self._high[token]
                del self._low[token]
                del self._close[token]
                del self._volume[token]


# ---------------------------------------------------------------------------
# LiveSession
# ---------------------------------------------------------------------------

class LiveSession:
    """
    Full trading-day orchestrator.

    Call startup() once before market open, then call process_candle_events()
    in a tight loop (every 1–2 seconds) from the main thread until market
    close, then call stop().
    """

    def __init__(self, kite, universe: list[str]):
        self.kite      = kite
        self.universe  = universe
        self.date_str  = datetime.now(tz=IST).strftime("%Y%m%d")

        self.token_to_ticker: dict[int, str]         = {}
        self.ticker_to_token: dict[str, int]         = {}
        self.df_15min:        dict[str, pd.DataFrame] = {}
        self.df_5min:         dict[str, pd.DataFrame] = {}
        self.active_alerts:   list[dict]              = []

        self._candle_queue: queue.Queue[_CandleEvent] = queue.Queue()
        self._cb_5min:  CandleBuilder | None = None
        self._cb_15min: CandleBuilder | None = None
        self._ticker_ws = None

    # ------------------------------------------------------------------
    # Startup
    # ------------------------------------------------------------------

    def startup(self) -> bool:
        """
        Resolve tokens, fetch warm-up history, connect WebSocket.
        Returns True on success.
        """
        # Resolve instrument tokens
        for ticker in self.universe:
            token = get_instrument_token(self.kite, ticker)
            if token is None:
                logger.warning("%s: instrument token not found — skipping", ticker)
                continue
            self.token_to_ticker[token]  = ticker
            self.ticker_to_token[ticker] = token

        if not self.token_to_ticker:
            logger.error("No valid instrument tokens — aborting")
            return False

        # Warm-up historical fetch (one call per stock per timeframe)
        logger.info(
            "Fetching warm-up data for %d stocks …", len(self.token_to_ticker)
        )
        for ticker in list(self.token_to_ticker.values()):
            df15 = fetch_15min_kite(ticker, kite=self.kite)
            df5  = fetch_5min_kite(ticker,  kite=self.kite)
            if df15 is not None:
                self.df_15min[ticker] = df15
            if df5 is not None:
                self.df_5min[ticker] = df5

        # Reload today's saved alerts (crash recovery / restart continuity)
        saved = load_state(self.date_str)
        if saved:
            self.active_alerts = saved
            logger.info("Reloaded %d alerts from today's state file", len(saved))

        # Build candle aggregators
        self._cb_5min  = CandleBuilder(5,  self._candle_queue, self.token_to_ticker)
        self._cb_15min = CandleBuilder(15, self._candle_queue, self.token_to_ticker)

        # Connect WebSocket
        self._start_websocket(list(self.token_to_ticker.keys()))
        logger.info("LiveSession started — %d stocks", len(self.token_to_ticker))
        return True

    def _start_websocket(self, tokens: list[int]) -> None:
        from kiteconnect import KiteTicker

        ticker_ws = KiteTicker(
            self.kite.api_key,
            self.kite.access_token,
            reconnect=True,          # built-in exponential back-off reconnect
            reconnect_max_tries=10,  # give up after 10 consecutive failures
        )

        def _on_connect(ws, response):
            ws.subscribe(tokens)
            ws.set_mode(ws.MODE_FULL, tokens)
            logger.info("WebSocket connected, subscribed %d instruments", len(tokens))

        def _on_ticks(ws, ticks):
            self._handle_ticks(ticks)

        def _on_reconnect(ws, attempt):
            logger.warning("WebSocket reconnecting (attempt %d) …", attempt)

        def _on_noreconnect(ws):
            logger.error("WebSocket failed to reconnect after max attempts — ticks stopped")

        def _on_close(ws, code, reason):
            logger.warning("WebSocket closed: %s %s", code, reason)

        def _on_error(ws, code, reason):
            logger.error("WebSocket error: %s %s", code, reason)

        ticker_ws.on_connect      = _on_connect
        ticker_ws.on_ticks        = _on_ticks
        ticker_ws.on_reconnect    = _on_reconnect
        ticker_ws.on_noreconnect  = _on_noreconnect
        ticker_ws.on_close        = _on_close
        ticker_ws.on_error        = _on_error
        ticker_ws.connect(threaded=True)
        self._ticker_ws = ticker_ws

    # ------------------------------------------------------------------
    # Tick handler (background thread)
    # ------------------------------------------------------------------

    def _handle_ticks(self, ticks: list[dict]) -> None:
        """WebSocket callback — runs in the KiteTicker background thread."""
        now = pd.Timestamp(datetime.now(tz=IST))
        for tick in ticks:
            token = tick.get("instrument_token")
            price = tick.get("last_price", 0.0)
            vol   = tick.get("volume_traded", 0)
            if not token or not price:
                continue
            if self._cb_5min:
                self._cb_5min.add_tick(token, float(price), int(vol), now)
            if self._cb_15min:
                self._cb_15min.add_tick(token, float(price), int(vol), now)

    # ------------------------------------------------------------------
    # Candle processing (main thread)
    # ------------------------------------------------------------------

    def process_candle_events(self) -> None:
        """
        Drain completed candles and run scans. Call from the main thread
        on a 1-second polling loop between 09:15 and 15:30 IST.
        """
        now      = pd.Timestamp(datetime.now(tz=IST))
        date_str = now.strftime("%Y%m%d")

        got_5min  = False
        got_15min = False

        while not self._candle_queue.empty():
            try:
                ticker, candle_ts, ohlcv, interval = self._candle_queue.get_nowait()
            except queue.Empty:
                break

            row = pd.DataFrame([ohlcv], index=pd.DatetimeIndex([candle_ts]))

            if interval == 5:
                self.df_5min[ticker] = pd.concat(
                    [self.df_5min[ticker], row]
                ) if ticker in self.df_5min else row
                self._run_exit_check(ticker, candle_ts, date_str)
                self._run_level2(ticker, candle_ts, date_str)
                got_5min = True

            elif interval == 15:
                self.df_15min[ticker] = pd.concat(
                    [self.df_15min[ticker], row]
                ) if ticker in self.df_15min else row
                got_15min = True

        # Level 1 scan: once per 15-min batch
        if got_15min:
            self._run_level1(now, date_str)

        # Expiry tick: once per 5-min batch
        if got_5min:
            prev = {id(a): a.get("status") for a in self.active_alerts}
            tick_expiry(self.active_alerts, now, date_str)
            for alert in self.active_alerts:
                if (prev.get(id(alert)) == "ACTIVE"
                        and alert.get("status") in ("EXPIRED", "EXPIRED_EOD")):
                    queue_message(format_expiry_alert(alert))

        if got_5min or got_15min:
            flush_queue()

    def _run_exit_check(
        self, ticker: str, candle_ts: pd.Timestamp, date_str: str
    ) -> None:
        """Check exit conditions for all TRIGGERED alerts on this ticker."""
        triggered = [
            a for a in self.active_alerts
            if a["stock"] == ticker and a.get("status") == "TRIGGERED"
        ]
        if not triggered or ticker not in self.df_5min:
            return

        df5    = self.df_5min[ticker]
        day_df = df5[df5.index.date == candle_ts.date()]
        if day_df.empty or len(day_df) < 2:
            return

        vwap    = calculate_vwap(day_df)
        rsi     = calculate_rsi(day_df["Close"], RSI_PERIOD_5MIN)
        idx     = len(day_df) - 1
        close   = float(day_df["Close"].iloc[idx])
        vwap_v  = None if pd.isna(vwap.iloc[idx])  else float(vwap.iloc[idx])
        rsi_v   = None if pd.isna(rsi.iloc[idx])   else float(rsi.iloc[idx])

        state_changed = False
        for alert in triggered:
            direction = alert["direction"]
            sl        = alert.get("stop_loss")
            reason    = None

            if direction == "BULLISH":
                if sl and close <= sl:
                    reason = f"SL hit ({close:.2f} ≤ {sl:.2f})"
                elif vwap_v is not None and close < vwap_v:
                    reason = f"Below VWAP ({close:.2f} < {vwap_v:.2f})"
                elif rsi_v is not None and rsi_v < 50:
                    reason = f"RSI < 50 ({rsi_v:.1f})"
            else:
                if sl and close >= sl:
                    reason = f"SL hit ({close:.2f} ≥ {sl:.2f})"
                elif vwap_v is not None and close > vwap_v:
                    reason = f"Above VWAP ({close:.2f} > {vwap_v:.2f})"
                elif rsi_v is not None and rsi_v > 50:
                    reason = f"RSI > 50 ({rsi_v:.1f})"

            if reason:
                alert["status"]          = "EXITED"
                alert["exit_price"]      = close
                alert["exit_reason"]     = reason
                alert["exit_timestamp"]  = str(candle_ts)
                queue_message(format_exit_alert(alert))
                logger.info("Exit: %s %s — %s", ticker, direction, reason)
                state_changed = True

        if state_changed:
            save_state(self.active_alerts, date_str)

    def _run_level2(
        self, ticker: str, candle_ts: pd.Timestamp, date_str: str
    ) -> None:
        """Run Level 2 scan for all ACTIVE alerts on this ticker."""
        alerts = [
            a for a in self.active_alerts
            if a["stock"] == ticker and a.get("status") == "ACTIVE"
        ]
        if not alerts or ticker not in self.df_5min:
            return

        df5    = self.df_5min[ticker]
        day_df = df5[df5.index.date == candle_ts.date()]

        # Align VWAP to the full df5 index so iloc[idx] never goes out of bounds.
        # Non-today rows stay NaN and are skipped by check_level2_conditions.
        vwap = pd.Series(dtype=float, index=df5.index)
        if not day_df.empty:
            vwap.update(calculate_vwap(day_df))

        for alert in alerts:
            result = scan_level2(alert, df5, vwap)
            if result:
                alert.update(result)
                queue_message(format_level2_alert(alert))
                save_state(self.active_alerts, date_str)
                logger.info(
                    "Level 2 trigger: %s %s at %s (entry %.2f, SL %.2f)",
                    ticker, alert["direction"], candle_ts,
                    alert["entry_close"], alert.get("stop_loss", 0),
                )

    def _run_level1(self, now: pd.Timestamp, date_str: str) -> None:
        """Run Level 1 divergence scan using accumulated warm-up DataFrames."""
        existing_keys = {_alert_key(a) for a in self.active_alerts}
        new_alerts: list[dict] = []

        for ticker, df15 in self.df_15min.items():
            new = _scan_ticker(ticker, "BOTH", df15, now, existing_keys,
                               confirmed=False)

            for alert in new:
                new_alerts.append(alert)
                queue_message(format_level1_alert(alert))
                logger.info(
                    "Level 1 alert: %s %s %s (rsi_gap=%.1f)",
                    ticker, alert["direction"], alert["timeframe"], alert["rsi_gap"],
                )

        logger.info(
            "Level 1 scan complete — %d stocks scanned, %d new alert(s)",
            len(self.df_15min), len(new_alerts),
        )

        if new_alerts:
            self.active_alerts.extend(new_alerts)
            save_state(self.active_alerts, date_str)

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def stop(self) -> None:
        """Flush remaining candles, stop WebSocket, send final messages."""
        logger.info("Stopping LiveSession …")
        if self._cb_5min:
            self._cb_5min.flush_all()
        if self._cb_15min:
            self._cb_15min.flush_all()
        self.process_candle_events()
        if self._ticker_ws:
            try:
                self._ticker_ws.close()
            except Exception:
                pass
        flush_queue()
        logger.info("LiveSession stopped")
