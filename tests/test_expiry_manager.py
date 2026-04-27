"""
Unit tests for the alert expiry manager.

All filesystem side-effects (save_state, log writes) are mocked so no
disk I/O occurs. A separate TestExpiredLog class validates the log-file
write using pytest's tmp_path fixture.
"""

import sys
from unittest.mock import patch, call

import pandas as pd
import pytest
import pytz

sys.path.insert(0, ".")
from src.expiry_manager import tick_expiry
from config import ALERT_CUTOFF, LEVEL2_EXPIRY_CANDLES

IST = pytz.timezone("Asia/Kolkata")

DATE_STR = "20240115"
BEFORE_CUTOFF = pd.Timestamp("2024-01-15 12:00").tz_localize(IST)
AT_CUTOFF     = pd.Timestamp(f"2024-01-15 {ALERT_CUTOFF}").tz_localize(IST)
AFTER_CUTOFF  = pd.Timestamp("2024-01-15 15:05").tz_localize(IST)


def _make_alert(
    status: str = "ACTIVE",
    stock: str  = "TEST",
    direction: str = "BULLISH",
    count: int  = 0,
) -> dict:
    return {
        "stock":              stock,
        "direction":          direction,
        "timeframe":          "15min",
        "timestamp":          str(pd.Timestamp("2024-01-15 09:30").tz_localize(IST)),
        "status":             status,
        "expiry_candle_count": count,
        "rsi_low_1": 30.0, "rsi_low_2": 38.0, "rsi_gap": 8.0,
        "price_low_1": 100.0, "price_low_2": 95.0,
        "volume_declining": True,
    }


# ---------------------------------------------------------------------------
# Main behaviour — save_state and _append_expiry_log both mocked
# ---------------------------------------------------------------------------

@patch("src.expiry_manager._append_expiry_log")
@patch("src.expiry_manager.save_state")
class TestTickExpiry:

    # ---- increment ----

    def test_active_alert_increments_count(self, mock_save, mock_log):
        alert = _make_alert(count=0)
        tick_expiry([alert], BEFORE_CUTOFF, DATE_STR)
        assert alert["expiry_candle_count"] == 1

    def test_count_stays_below_limit(self, mock_save, mock_log):
        alert = _make_alert(count=LEVEL2_EXPIRY_CANDLES - 2)
        tick_expiry([alert], BEFORE_CUTOFF, DATE_STR)
        assert alert["status"] == "ACTIVE"

    def test_multiple_ticks_accumulate(self, mock_save, mock_log):
        alert = _make_alert(count=0)
        for _ in range(3):
            tick_expiry([alert], BEFORE_CUTOFF, DATE_STR)
        assert alert["expiry_candle_count"] == 3

    # ---- candle expiry ----

    def test_expires_when_count_reaches_limit(self, mock_save, mock_log):
        alert = _make_alert(count=LEVEL2_EXPIRY_CANDLES - 1)
        tick_expiry([alert], BEFORE_CUTOFF, DATE_STR)
        assert alert["status"] == "EXPIRED"
        assert alert["expiry_candle_count"] == LEVEL2_EXPIRY_CANDLES

    def test_candle_expiry_saves_state(self, mock_save, mock_log):
        alert = _make_alert(count=LEVEL2_EXPIRY_CANDLES - 1)
        tick_expiry([alert], BEFORE_CUTOFF, DATE_STR)
        mock_save.assert_called_once_with([alert], DATE_STR)

    def test_candle_expiry_writes_log(self, mock_save, mock_log):
        alert = _make_alert(count=LEVEL2_EXPIRY_CANDLES - 1)
        tick_expiry([alert], BEFORE_CUTOFF, DATE_STR)
        mock_log.assert_called_once()

    def test_already_over_limit_still_expires(self, mock_save, mock_log):
        # Alert loaded from disk that somehow already hit the limit
        alert = _make_alert(count=LEVEL2_EXPIRY_CANDLES)
        tick_expiry([alert], BEFORE_CUTOFF, DATE_STR)
        assert alert["status"] == "EXPIRED"

    # ---- EOD expiry ----

    def test_eod_expires_at_cutoff(self, mock_save, mock_log):
        alert = _make_alert(count=0)
        tick_expiry([alert], AT_CUTOFF, DATE_STR)
        assert alert["status"] == "EXPIRED_EOD"

    def test_eod_expires_past_cutoff(self, mock_save, mock_log):
        alert = _make_alert(count=0)
        tick_expiry([alert], AFTER_CUTOFF, DATE_STR)
        assert alert["status"] == "EXPIRED_EOD"

    def test_eod_overrides_partial_count(self, mock_save, mock_log):
        alert = _make_alert(count=1)
        tick_expiry([alert], AT_CUTOFF, DATE_STR)
        assert alert["status"] == "EXPIRED_EOD"

    def test_eod_does_not_increment_count(self, mock_save, mock_log):
        # EOD path skips the increment step
        alert = _make_alert(count=2)
        tick_expiry([alert], AT_CUTOFF, DATE_STR)
        assert alert["expiry_candle_count"] == 2

    def test_eod_saves_state(self, mock_save, mock_log):
        alert = _make_alert(count=0)
        tick_expiry([alert], AT_CUTOFF, DATE_STR)
        mock_save.assert_called_once_with([alert], DATE_STR)

    def test_eod_writes_log(self, mock_save, mock_log):
        alert = _make_alert(count=0)
        tick_expiry([alert], AT_CUTOFF, DATE_STR)
        mock_log.assert_called_once()

    # ---- non-ACTIVE alerts untouched ----

    def test_triggered_alert_not_affected(self, mock_save, mock_log):
        alert = _make_alert(status="TRIGGERED", count=0)
        tick_expiry([alert], BEFORE_CUTOFF, DATE_STR)
        assert alert["status"] == "TRIGGERED"
        assert alert["expiry_candle_count"] == 0

    def test_expired_alert_not_reprocessed(self, mock_save, mock_log):
        alert = _make_alert(status="EXPIRED", count=5)
        tick_expiry([alert], BEFORE_CUTOFF, DATE_STR)
        assert alert["status"] == "EXPIRED"
        assert alert["expiry_candle_count"] == 5

    def test_expired_eod_not_reprocessed(self, mock_save, mock_log):
        alert = _make_alert(status="EXPIRED_EOD", count=3)
        tick_expiry([alert], AT_CUTOFF, DATE_STR)
        assert alert["status"] == "EXPIRED_EOD"
        assert alert["expiry_candle_count"] == 3

    # ---- no side-effects when nothing changes ----

    def test_no_save_when_no_expiry(self, mock_save, mock_log):
        alert = _make_alert(count=0)
        tick_expiry([alert], BEFORE_CUTOFF, DATE_STR)
        mock_save.assert_not_called()

    def test_no_log_when_no_expiry(self, mock_save, mock_log):
        alert = _make_alert(count=0)
        tick_expiry([alert], BEFORE_CUTOFF, DATE_STR)
        mock_log.assert_not_called()

    # ---- mixed-status list ----

    def test_only_active_alerts_incremented(self, mock_save, mock_log):
        active    = _make_alert(status="ACTIVE",    count=1)
        triggered = _make_alert(status="TRIGGERED", count=0)
        expired   = _make_alert(status="EXPIRED",   count=5)
        tick_expiry([active, triggered, expired], BEFORE_CUTOFF, DATE_STR)
        assert active["expiry_candle_count"]    == 2
        assert triggered["expiry_candle_count"] == 0
        assert expired["expiry_candle_count"]   == 5

    def test_partial_expiry_saves_once(self, mock_save, mock_log):
        expiring  = _make_alert(status="ACTIVE", count=LEVEL2_EXPIRY_CANDLES - 1)
        surviving = _make_alert(status="ACTIVE", count=0)
        tick_expiry([expiring, surviving], BEFORE_CUTOFF, DATE_STR)
        assert expiring["status"]  == "EXPIRED"
        assert surviving["status"] == "ACTIVE"
        mock_save.assert_called_once()

    def test_two_alerts_both_expire_saves_once(self, mock_save, mock_log):
        a1 = _make_alert(status="ACTIVE", count=LEVEL2_EXPIRY_CANDLES - 1)
        a2 = _make_alert(status="ACTIVE", count=LEVEL2_EXPIRY_CANDLES - 1)
        tick_expiry([a1, a2], BEFORE_CUTOFF, DATE_STR)
        assert a1["status"] == a2["status"] == "EXPIRED"
        mock_save.assert_called_once()

    def test_empty_list_returns_empty(self, mock_save, mock_log):
        result = tick_expiry([], BEFORE_CUTOFF, DATE_STR)
        assert result == []
        mock_save.assert_not_called()

    def test_returns_same_list_object(self, mock_save, mock_log):
        alerts = [_make_alert()]
        result = tick_expiry(alerts, BEFORE_CUTOFF, DATE_STR)
        assert result is alerts


# ---------------------------------------------------------------------------
# Log-file content — real file I/O via tmp_path, save_state still mocked
# ---------------------------------------------------------------------------

class TestExpiredLog:
    @patch("src.expiry_manager.save_state")
    def test_log_file_created_on_expiry(self, mock_save, tmp_path, monkeypatch):
        monkeypatch.setattr("src.expiry_manager._LOG_DIR", tmp_path)
        alert = _make_alert(count=LEVEL2_EXPIRY_CANDLES - 1)
        tick_expiry([alert], BEFORE_CUTOFF, DATE_STR)
        assert (tmp_path / f"expired_{DATE_STR}.txt").exists()

    @patch("src.expiry_manager.save_state")
    def test_log_contains_stock_and_status(self, mock_save, tmp_path, monkeypatch):
        monkeypatch.setattr("src.expiry_manager._LOG_DIR", tmp_path)
        alert = _make_alert(stock="RELIANCE", count=LEVEL2_EXPIRY_CANDLES - 1)
        tick_expiry([alert], BEFORE_CUTOFF, DATE_STR)
        content = (tmp_path / f"expired_{DATE_STR}.txt").read_text()
        assert "RELIANCE" in content
        assert "EXPIRED" in content

    @patch("src.expiry_manager.save_state")
    def test_log_contains_eod_status(self, mock_save, tmp_path, monkeypatch):
        monkeypatch.setattr("src.expiry_manager._LOG_DIR", tmp_path)
        alert = _make_alert(stock="HDFC", count=1)
        tick_expiry([alert], AT_CUTOFF, DATE_STR)
        content = (tmp_path / f"expired_{DATE_STR}.txt").read_text()
        assert "EXPIRED_EOD" in content
        assert "HDFC" in content

    @patch("src.expiry_manager.save_state")
    def test_multiple_expirations_append_separate_lines(self, mock_save, tmp_path, monkeypatch):
        monkeypatch.setattr("src.expiry_manager._LOG_DIR", tmp_path)
        a1 = _make_alert(stock="AAA", count=LEVEL2_EXPIRY_CANDLES - 1)
        a2 = _make_alert(stock="BBB", count=LEVEL2_EXPIRY_CANDLES - 1)
        tick_expiry([a1, a2], BEFORE_CUTOFF, DATE_STR)
        lines = (tmp_path / f"expired_{DATE_STR}.txt").read_text().splitlines()
        assert len(lines) == 2
        assert any("AAA" in l for l in lines)
        assert any("BBB" in l for l in lines)
