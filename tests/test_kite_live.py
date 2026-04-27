"""
Unit tests for CandleBuilder and LiveSession in src/kite_live.py.

All external dependencies (KiteTicker, kite_data fetch functions,
alert/scan modules, Telegram) are mocked — no live credentials required.
"""

import queue
import threading
from datetime import datetime
from unittest.mock import MagicMock, patch, call

import pandas as pd
import pytest
import pytz

from src.kite_live import CandleBuilder, LiveSession

IST = pytz.timezone("Asia/Kolkata")


def _ts(h: int, m: int, s: int = 0) -> pd.Timestamp:
    """IST timestamp on 2024-01-15 (uses localize to get correct +05:30 offset)."""
    return pd.Timestamp(IST.localize(datetime(2024, 1, 15, h, m, s)))


# ---------------------------------------------------------------------------
# CandleBuilder._floor_ts
# ---------------------------------------------------------------------------

class TestFloorTs:
    def _builder(self, interval: int) -> CandleBuilder:
        return CandleBuilder(interval, queue.Queue(), {})

    def test_5min_on_boundary(self):
        b = self._builder(5)
        assert b._floor_ts(_ts(9, 15)) == _ts(9, 15)

    def test_5min_mid_candle(self):
        b = self._builder(5)
        assert b._floor_ts(_ts(9, 17)) == _ts(9, 15)

    def test_5min_last_second_of_candle(self):
        b = self._builder(5)
        assert b._floor_ts(_ts(9, 19, 59)) == _ts(9, 15)

    def test_5min_next_boundary(self):
        b = self._builder(5)
        assert b._floor_ts(_ts(9, 20)) == _ts(9, 20)

    def test_15min_on_boundary(self):
        b = self._builder(15)
        assert b._floor_ts(_ts(9, 15)) == _ts(9, 15)

    def test_15min_mid_candle(self):
        b = self._builder(15)
        assert b._floor_ts(_ts(9, 22)) == _ts(9, 15)

    def test_15min_next_boundary(self):
        b = self._builder(15)
        assert b._floor_ts(_ts(9, 30)) == _ts(9, 30)

    def test_second_and_microsecond_stripped(self):
        b = self._builder(5)
        floored = b._floor_ts(_ts(10, 3, 45))
        assert floored.second == 0
        assert floored.microsecond == 0

    def test_hour_boundary(self):
        b = self._builder(15)
        assert b._floor_ts(_ts(11, 0)) == _ts(11, 0)


# ---------------------------------------------------------------------------
# CandleBuilder.add_tick — first tick initialises state
# ---------------------------------------------------------------------------

class TestCandleBuilderFirstTick:
    def setup_method(self):
        self.q = queue.Queue()
        self.b = CandleBuilder(5, self.q, {1: "RELIANCE"})

    def test_first_tick_no_candle_pushed(self):
        self.b.add_tick(1, 100.0, 5000, _ts(9, 16))
        assert self.q.empty()

    def test_first_tick_volume_is_zero(self):
        self.b.add_tick(1, 100.0, 5000, _ts(9, 16))
        assert self.b._volume[1] == 0

    def test_first_tick_initialises_ohlc(self):
        self.b.add_tick(1, 102.5, 3000, _ts(9, 16))
        assert self.b._open[1] == 102.5
        assert self.b._high[1] == 102.5
        assert self.b._low[1] == 102.5
        assert self.b._close[1] == 102.5

    def test_first_tick_saves_cum_vol(self):
        self.b.add_tick(1, 100.0, 7777, _ts(9, 16))
        assert self.b._last_cum_vol[1] == 7777


# ---------------------------------------------------------------------------
# CandleBuilder.add_tick — same candle updates
# ---------------------------------------------------------------------------

class TestCandleBuilderSameCandle:
    def setup_method(self):
        self.q = queue.Queue()
        self.b = CandleBuilder(5, self.q, {1: "RELIANCE"})
        self.b.add_tick(1, 100.0, 1000, _ts(9, 16))  # init

    def test_high_updated(self):
        self.b.add_tick(1, 103.0, 1200, _ts(9, 17))
        assert self.b._high[1] == 103.0

    def test_low_updated(self):
        self.b.add_tick(1, 97.0, 1200, _ts(9, 17))
        assert self.b._low[1] == 97.0

    def test_close_updated(self):
        self.b.add_tick(1, 101.5, 1200, _ts(9, 17))
        assert self.b._close[1] == 101.5

    def test_open_unchanged(self):
        self.b.add_tick(1, 105.0, 1200, _ts(9, 17))
        assert self.b._open[1] == 100.0

    def test_volume_accumulates_delta(self):
        self.b.add_tick(1, 100.0, 1300, _ts(9, 17))  # delta = 300
        self.b.add_tick(1, 100.0, 1500, _ts(9, 18))  # delta = 200
        assert self.b._volume[1] == 500

    def test_no_candle_pushed_same_interval(self):
        self.b.add_tick(1, 101.0, 1100, _ts(9, 17))
        self.b.add_tick(1, 102.0, 1200, _ts(9, 19))
        assert self.q.empty()


# ---------------------------------------------------------------------------
# CandleBuilder.add_tick — new candle pushes completed candle
# ---------------------------------------------------------------------------

class TestCandleBuilderNewCandle:
    def setup_method(self):
        self.q = queue.Queue()
        self.b = CandleBuilder(5, self.q, {1: "RELIANCE"})
        # Candle 1: 09:15–09:19
        self.b.add_tick(1, 100.0, 1000, _ts(9, 15))  # init, vol=0
        self.b.add_tick(1, 101.0, 1200, _ts(9, 16))  # high=101, delta=200
        self.b.add_tick(1, 99.5,  1400, _ts(9, 18))  # low=99.5, delta=200

    def test_new_candle_tick_pushes_completed(self):
        self.b.add_tick(1, 102.0, 1600, _ts(9, 20))  # new candle
        assert not self.q.empty()

    def test_completed_candle_ohlcv(self):
        self.b.add_tick(1, 102.0, 1600, _ts(9, 20))
        ticker, ts, ohlcv, interval = self.q.get_nowait()
        assert ticker == "RELIANCE"
        assert ts == _ts(9, 15)
        assert ohlcv["Open"] == 100.0
        assert ohlcv["High"] == 101.0
        assert ohlcv["Low"] == 99.5
        assert ohlcv["Close"] == 99.5  # last close before new candle
        assert ohlcv["Volume"] == 400.0  # 200+200 (first tick vol=0)
        assert interval == 5

    def test_new_candle_starts_fresh(self):
        self.b.add_tick(1, 102.0, 1600, _ts(9, 20))
        assert self.b._open[1] == 102.0
        assert self.b._high[1] == 102.0
        assert self.b._low[1] == 102.0
        assert self.b._close[1] == 102.0

    def test_new_candle_volume_is_delta(self):
        self.b.add_tick(1, 102.0, 1600, _ts(9, 20))  # delta = 1600-1400 = 200
        assert self.b._volume[1] == 200

    def test_ticker_name_from_map(self):
        b = CandleBuilder(5, self.q, {1: "INFY"})
        b.add_tick(1, 100.0, 1000, _ts(9, 15))
        b.add_tick(1, 101.0, 1100, _ts(9, 20))
        ticker, *_ = self.q.get_nowait()
        assert ticker == "INFY"

    def test_unknown_token_uses_str(self):
        b = CandleBuilder(5, self.q, {})
        b.add_tick(99, 100.0, 1000, _ts(9, 15))
        b.add_tick(99, 101.0, 1100, _ts(9, 20))
        ticker, *_ = self.q.get_nowait()
        assert ticker == "99"


# ---------------------------------------------------------------------------
# CandleBuilder — multiple tokens independent
# ---------------------------------------------------------------------------

class TestCandleBuilderMultiToken:
    def test_two_tokens_independent(self):
        q = queue.Queue()
        b = CandleBuilder(5, q, {1: "A", 2: "B"})
        b.add_tick(1, 100.0, 1000, _ts(9, 15))
        b.add_tick(2, 200.0, 2000, _ts(9, 15))
        b.add_tick(1, 101.0, 1100, _ts(9, 16))
        b.add_tick(2, 201.0, 2100, _ts(9, 16))
        assert b._close[1] == 101.0
        assert b._close[2] == 201.0

    def test_close_one_token_leaves_other_open(self):
        q = queue.Queue()
        b = CandleBuilder(5, q, {1: "A", 2: "B"})
        b.add_tick(1, 100.0, 1000, _ts(9, 15))
        b.add_tick(2, 200.0, 2000, _ts(9, 15))
        b.add_tick(1, 101.0, 1100, _ts(9, 20))  # closes token 1 candle
        assert q.qsize() == 1
        ticker, *_ = q.get_nowait()
        assert ticker == "A"


# ---------------------------------------------------------------------------
# CandleBuilder — volume delta never negative
# ---------------------------------------------------------------------------

class TestCandleBuilderVolumeEdge:
    def test_volume_delta_never_negative(self):
        q = queue.Queue()
        b = CandleBuilder(5, q, {1: "X"})
        b.add_tick(1, 100.0, 5000, _ts(9, 15))
        b.add_tick(1, 100.0, 3000, _ts(9, 16))  # cum vol went backward
        assert b._volume[1] == 0  # max(0, 3000-5000) = 0


# ---------------------------------------------------------------------------
# CandleBuilder.flush_all
# ---------------------------------------------------------------------------

class TestFlushAll:
    def test_flushes_all_tokens(self):
        q = queue.Queue()
        b = CandleBuilder(5, q, {1: "A", 2: "B"})
        b.add_tick(1, 100.0, 1000, _ts(9, 15))
        b.add_tick(2, 200.0, 2000, _ts(9, 15))
        b.flush_all()
        assert q.qsize() == 2

    def test_flush_clears_state(self):
        q = queue.Queue()
        b = CandleBuilder(5, q, {1: "A"})
        b.add_tick(1, 100.0, 1000, _ts(9, 15))
        b.flush_all()
        assert 1 not in b._candle_ts
        assert 1 not in b._open

    def test_flush_empty_is_noop(self):
        q = queue.Queue()
        b = CandleBuilder(5, q, {})
        b.flush_all()  # should not raise
        assert q.empty()

    def test_flush_pushes_correct_interval(self):
        q = queue.Queue()
        b = CandleBuilder(15, q, {1: "A"})
        b.add_tick(1, 100.0, 1000, _ts(9, 15))
        b.flush_all()
        *_, interval = q.get_nowait()
        assert interval == 15


# ---------------------------------------------------------------------------
# CandleBuilder — thread safety (smoke test)
# ---------------------------------------------------------------------------

class TestCandleBuilderThreadSafety:
    def test_concurrent_add_tick_no_exception(self):
        q = queue.Queue()
        b = CandleBuilder(5, q, {i: f"T{i}" for i in range(10)})
        errors = []

        def _worker(token):
            try:
                for minute in range(9 * 60 + 15, 9 * 60 + 40):
                    h, m = divmod(minute, 60)
                    b.add_tick(token, 100.0 + token, 1000 * minute, _ts(h, m))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors


# ---------------------------------------------------------------------------
# LiveSession.startup — mocked
# ---------------------------------------------------------------------------

class TestLiveSessionStartup:
    def _make_session(self):
        kite = MagicMock()
        kite.api_key      = "key"
        kite.access_token = "tok"
        return LiveSession(kite, ["RELIANCE.NS", "INFY.NS"])

    @patch("src.kite_live.get_instrument_token")
    @patch("src.kite_live.fetch_15min_kite")
    @patch("src.kite_live.fetch_5min_kite")
    @patch("kiteconnect.KiteTicker")
    def test_startup_returns_true(self, MockTicker, mock_5min, mock_15min, mock_token):
        mock_token.side_effect = [111, 222]
        mock_15min.return_value = pd.DataFrame(
            {"Open": [1.0], "High": [2.0], "Low": [0.5], "Close": [1.5], "Volume": [100.0]},
            index=pd.DatetimeIndex([_ts(9, 15)]),
        )
        mock_5min.return_value = mock_15min.return_value
        MockTicker.return_value.connect = MagicMock()

        sess = self._make_session()
        result = sess.startup()
        assert result is True

    @patch("src.kite_live.get_instrument_token")
    def test_startup_returns_false_no_tokens(self, mock_token):
        mock_token.return_value = None
        sess = self._make_session()
        result = sess.startup()
        assert result is False

    @patch("src.kite_live.get_instrument_token")
    @patch("src.kite_live.fetch_15min_kite")
    @patch("src.kite_live.fetch_5min_kite")
    @patch("kiteconnect.KiteTicker")
    def test_startup_resolves_tokens(self, MockTicker, mock_5min, mock_15min, mock_token):
        mock_token.side_effect = [111, 222]
        mock_15min.return_value = None
        mock_5min.return_value  = None
        MockTicker.return_value.connect = MagicMock()

        sess = self._make_session()
        sess.startup()
        assert sess.token_to_ticker == {111: "RELIANCE.NS", 222: "INFY.NS"}

    @patch("src.kite_live.get_instrument_token")
    @patch("src.kite_live.fetch_15min_kite")
    @patch("src.kite_live.fetch_5min_kite")
    @patch("kiteconnect.KiteTicker")
    def test_startup_skips_none_token(self, MockTicker, mock_5min, mock_15min, mock_token):
        mock_token.side_effect = [111, None]
        mock_15min.return_value = None
        mock_5min.return_value  = None
        MockTicker.return_value.connect = MagicMock()

        sess = self._make_session()
        sess.startup()
        assert 111 in sess.token_to_ticker
        assert 222 not in sess.token_to_ticker


# ---------------------------------------------------------------------------
# LiveSession.process_candle_events — routing
# ---------------------------------------------------------------------------

class TestProcessCandleEvents:
    def _session_with_candle(self, interval: int, ticker="RELIANCE.NS") -> LiveSession:
        """Return a LiveSession with one pre-queued candle event."""
        kite = MagicMock()
        sess = LiveSession(kite, [ticker])
        sess.token_to_ticker = {1: ticker}
        sess.ticker_to_token = {ticker: 1}
        ohlcv = {"Open": 100.0, "High": 102.0, "Low": 99.0, "Close": 101.0, "Volume": 500.0}
        sess._candle_queue.put((ticker, _ts(9, 15), ohlcv, interval))
        return sess

    @patch("src.kite_live.flush_queue")
    @patch("src.kite_live.tick_expiry")
    @patch("src.kite_live.scan_level2")
    def test_5min_event_appended_to_df(self, mock_scan, mock_expiry, mock_flush):
        mock_scan.return_value = None
        sess = self._session_with_candle(5)
        sess.process_candle_events()
        assert "RELIANCE.NS" in sess.df_5min
        assert len(sess.df_5min["RELIANCE.NS"]) == 1

    @patch("src.kite_live.flush_queue")
    @patch("src.kite_live._scan_ticker")
    def test_15min_event_appended_to_df(self, mock_scan, mock_flush):
        mock_scan.return_value = []
        sess = self._session_with_candle(15)
        sess.process_candle_events()
        assert "RELIANCE.NS" in sess.df_15min
        assert len(sess.df_15min["RELIANCE.NS"]) == 1

    @patch("src.kite_live.flush_queue")
    @patch("src.kite_live.tick_expiry")
    @patch("src.kite_live.scan_level2")
    def test_5min_triggers_expiry_tick(self, mock_scan, mock_expiry, mock_flush):
        mock_scan.return_value = None
        mock_expiry.return_value = []
        sess = self._session_with_candle(5)
        sess.process_candle_events()
        mock_expiry.assert_called_once()

    @patch("src.kite_live.flush_queue")
    @patch("src.kite_live._scan_ticker")
    def test_15min_triggers_level1(self, mock_scan, mock_flush):
        mock_scan.return_value = []
        sess = self._session_with_candle(15)
        sess.process_candle_events()
        mock_scan.assert_called()

    @patch("src.kite_live.flush_queue")
    @patch("src.kite_live.tick_expiry")
    @patch("src.kite_live.scan_level2")
    def test_flush_called_after_5min(self, mock_scan, mock_expiry, mock_flush):
        mock_scan.return_value = None
        mock_expiry.return_value = []
        sess = self._session_with_candle(5)
        sess.process_candle_events()
        mock_flush.assert_called_once()

    @patch("src.kite_live.flush_queue")
    def test_empty_queue_no_flush(self, mock_flush):
        kite = MagicMock()
        sess = LiveSession(kite, [])
        sess.process_candle_events()
        mock_flush.assert_not_called()

    @patch("src.kite_live.flush_queue")
    @patch("src.kite_live.tick_expiry")
    @patch("src.kite_live.scan_level2")
    def test_5min_candle_concat_with_existing(self, mock_scan, mock_expiry, mock_flush):
        mock_scan.return_value = None
        mock_expiry.return_value = []
        sess = self._session_with_candle(5)
        # Pre-populate df_5min with one earlier row
        sess.df_5min["RELIANCE.NS"] = pd.DataFrame(
            {"Open": [99.0], "High": [100.0], "Low": [98.0], "Close": [99.5], "Volume": [300.0]},
            index=pd.DatetimeIndex([_ts(9, 10)]),
        )
        sess.process_candle_events()
        assert len(sess.df_5min["RELIANCE.NS"]) == 2


# ---------------------------------------------------------------------------
# LiveSession._run_level2 — Level 2 scan routing
# ---------------------------------------------------------------------------

class TestRunLevel2:
    @patch("src.kite_live.flush_queue")
    @patch("src.kite_live.format_level2_alert")
    @patch("src.kite_live.queue_message")
    @patch("src.kite_live.scan_level2")
    def test_level2_trigger_marks_alert(self, mock_scan, mock_queue, mock_fmt, mock_flush):
        mock_scan.return_value = {"direction": "BULLISH", "entry_close": 101.0}
        mock_fmt.return_value = "msg"

        kite = MagicMock()
        sess = LiveSession(kite, [])
        alert = {"stock": "RELIANCE.NS", "status": "ACTIVE", "direction": "BULLISH"}
        sess.active_alerts = [alert]
        sess.df_5min["RELIANCE.NS"] = pd.DataFrame(
            {"Open": [100.0], "High": [101.0], "Low": [99.0], "Close": [100.5], "Volume": [500.0]},
            index=pd.DatetimeIndex([_ts(9, 15)]),
        )
        sess._run_level2("RELIANCE.NS", _ts(9, 20), "20240115")
        assert alert["status"] == "TRIGGERED"
        mock_queue.assert_called_once()

    @patch("src.kite_live.scan_level2")
    def test_level2_no_active_alerts_skips_scan(self, mock_scan):
        kite = MagicMock()
        sess = LiveSession(kite, [])
        sess.active_alerts = []
        sess._run_level2("RELIANCE.NS", _ts(9, 20), "20240115")
        mock_scan.assert_not_called()

    @patch("src.kite_live.scan_level2")
    def test_level2_no_df5_skips_scan(self, mock_scan):
        kite = MagicMock()
        sess = LiveSession(kite, [])
        sess.active_alerts = [{"stock": "RELIANCE.NS", "status": "ACTIVE"}]
        sess._run_level2("RELIANCE.NS", _ts(9, 20), "20240115")
        mock_scan.assert_not_called()


# ---------------------------------------------------------------------------
# LiveSession.stop
# ---------------------------------------------------------------------------

class TestLiveSessionStop:
    @patch("src.kite_live.flush_queue")
    @patch("src.kite_live.scan_level2")
    @patch("src.kite_live.tick_expiry")
    def test_stop_closes_websocket(self, mock_expiry, mock_scan, mock_flush):
        mock_expiry.return_value = []
        mock_scan.return_value   = None
        kite  = MagicMock()
        sess  = LiveSession(kite, [])
        ws    = MagicMock()
        sess._ticker_ws  = ws
        sess._cb_5min    = CandleBuilder(5,  sess._candle_queue, {})
        sess._cb_15min   = CandleBuilder(15, sess._candle_queue, {})
        sess.stop()
        ws.close.assert_called_once()

    @patch("src.kite_live.flush_queue")
    def test_stop_tolerates_ws_error(self, mock_flush):
        kite = MagicMock()
        sess = LiveSession(kite, [])
        ws   = MagicMock()
        ws.close.side_effect = Exception("already closed")
        sess._ticker_ws  = ws
        sess._cb_5min    = CandleBuilder(5,  sess._candle_queue, {})
        sess._cb_15min   = CandleBuilder(15, sess._candle_queue, {})
        sess.stop()  # must not raise

    @patch("src.kite_live.flush_queue")
    def test_stop_without_websocket(self, mock_flush):
        kite = MagicMock()
        sess = LiveSession(kite, [])
        sess._cb_5min  = CandleBuilder(5,  sess._candle_queue, {})
        sess._cb_15min = CandleBuilder(15, sess._candle_queue, {})
        sess.stop()  # must not raise
