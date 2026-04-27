"""
Unit tests for the Telegram notification sender.

All network calls are mocked. Tests for send_message patch requests.post;
tests for flush_queue additionally patch time.sleep. Each test that touches
the module-level queue clears it in setup_method to prevent leakage between
tests.
"""

import sys
from unittest.mock import MagicMock, patch, call

import pytest

sys.path.insert(0, ".")
import src.telegram_bot as tbot
from src.telegram_bot import (
    flush_queue,
    format_expiry_alert,
    format_level1_alert,
    format_level2_alert,
    queue_message,
    send_message,
)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

def _l1_alert() -> dict:
    return {
        "stock":           "RELIANCE",
        "direction":       "BULLISH",
        "timeframe":       "15min",
        "timestamp":       "2024-01-15 10:30:00+05:30",
        "status":          "ACTIVE",
        "expiry_candle_count": 0,
        "rsi_low_1":       30.0,
        "rsi_low_2":       38.5,
        "rsi_gap":         8.5,
        "price_low_1":     2400.0,
        "price_low_2":     2380.0,
        "volume_declining": True,
    }


def _l2_result() -> dict:
    return {
        "stock":               "RELIANCE",
        "direction":           "BULLISH",
        "entry_close":         2450.50,
        "volume":              125000,
        "volume_20sma":        98500.0,
        "vwap":                2445.20,
        "vwap_status":         "ABOVE",
        "rsi_5min":            58.3,
        "timestamp":           "2024-01-15 10:35:00+05:30",
        "divergence_timeframe": "15min",
        "level1_timestamp":    "2024-01-15 10:30:00+05:30",
        "status":              "TRIGGERED",
    }


def _expired_alert(status: str = "EXPIRED", count: int = 5) -> dict:
    a = _l1_alert()
    a["status"] = status
    a["expiry_candle_count"] = count
    return a


# ---------------------------------------------------------------------------
# format_level1_alert
# ---------------------------------------------------------------------------

class TestFormatLevel1:
    def test_contains_stock(self):
        assert "RELIANCE" in format_level1_alert(_l1_alert())

    def test_contains_direction(self):
        assert "BULLISH" in format_level1_alert(_l1_alert())

    def test_contains_timeframe(self):
        assert "15min" in format_level1_alert(_l1_alert())

    def test_contains_rsi_gap(self):
        msg = format_level1_alert(_l1_alert())
        assert "8.5" in msg

    def test_contains_rsi_values(self):
        msg = format_level1_alert(_l1_alert())
        assert "30.0" in msg
        assert "38.5" in msg

    def test_volume_declining_yes(self):
        assert "Yes" in format_level1_alert(_l1_alert())

    def test_volume_declining_no(self):
        alert = _l1_alert()
        alert["volume_declining"] = False
        assert "No" in format_level1_alert(alert)

    def test_contains_timestamp(self):
        assert "10:30" in format_level1_alert(_l1_alert())

    def test_contains_level1_header(self):
        assert "LEVEL 1" in format_level1_alert(_l1_alert())

    def test_bearish_direction(self):
        alert = _l1_alert()
        alert["direction"] = "BEARISH"
        assert "BEARISH" in format_level1_alert(alert)


# ---------------------------------------------------------------------------
# format_level2_alert
# ---------------------------------------------------------------------------

class TestFormatLevel2:
    def test_contains_stock(self):
        assert "RELIANCE" in format_level2_alert(_l2_result())

    def test_contains_direction(self):
        assert "BULLISH" in format_level2_alert(_l2_result())

    def test_contains_entry_close(self):
        assert "2450.5" in format_level2_alert(_l2_result())

    def test_contains_volume(self):
        assert "125" in format_level2_alert(_l2_result())

    def test_contains_vwap(self):
        assert "2445.2" in format_level2_alert(_l2_result())

    def test_contains_vwap_status_above(self):
        assert "ABOVE" in format_level2_alert(_l2_result())

    def test_contains_vwap_status_below(self):
        result = _l2_result()
        result["vwap_status"] = "BELOW"
        assert "BELOW" in format_level2_alert(result)

    def test_contains_rsi(self):
        assert "58.3" in format_level2_alert(_l2_result())

    def test_contains_signal_time(self):
        assert "10:35" in format_level2_alert(_l2_result())

    def test_contains_l1_time(self):
        assert "10:30" in format_level2_alert(_l2_result())

    def test_contains_level2_header(self):
        assert "LEVEL 2" in format_level2_alert(_l2_result())


# ---------------------------------------------------------------------------
# format_expiry_alert
# ---------------------------------------------------------------------------

class TestFormatExpiry:
    def test_contains_stock(self):
        assert "RELIANCE" in format_expiry_alert(_expired_alert())

    def test_contains_direction(self):
        assert "BULLISH" in format_expiry_alert(_expired_alert())

    def test_contains_timeframe(self):
        assert "15min" in format_expiry_alert(_expired_alert())

    def test_expired_contains_candle_count(self):
        msg = format_expiry_alert(_expired_alert(status="EXPIRED", count=5))
        assert "5" in msg
        assert "EXPIRED" in msg

    def test_expired_eod_contains_eod_text(self):
        msg = format_expiry_alert(_expired_alert(status="EXPIRED_EOD", count=2))
        assert "EXPIRED_EOD" in msg
        assert "end of day" in msg

    def test_contains_l1_timestamp(self):
        assert "10:30" in format_expiry_alert(_expired_alert())

    def test_contains_expired_header(self):
        assert "EXPIRED" in format_expiry_alert(_expired_alert())


# ---------------------------------------------------------------------------
# send_message
# ---------------------------------------------------------------------------

class TestSendMessage:
    def test_returns_true_on_200(self):
        mock_resp = MagicMock()
        mock_resp.ok = True
        with patch("src.telegram_bot.requests.post", return_value=mock_resp):
            with patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "123"}):
                assert send_message("hello") is True

    def test_returns_false_on_http_error(self):
        mock_resp = MagicMock()
        mock_resp.ok = False
        mock_resp.status_code = 401
        mock_resp.text = "Unauthorized"
        with patch("src.telegram_bot.requests.post", return_value=mock_resp):
            with patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "123"}):
                assert send_message("hello") is False

    def test_returns_false_on_network_exception(self):
        with patch("src.telegram_bot.requests.post", side_effect=ConnectionError("timeout")):
            with patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "123"}):
                assert send_message("hello") is False

    def test_returns_false_when_token_missing(self):
        env = {"TELEGRAM_CHAT_ID": "123"}
        env.pop("TELEGRAM_BOT_TOKEN", None)
        with patch.dict("os.environ", env, clear=True):
            assert send_message("hello") is False

    def test_returns_false_when_chat_id_missing(self):
        env = {"TELEGRAM_BOT_TOKEN": "tok"}
        env.pop("TELEGRAM_CHAT_ID", None)
        with patch.dict("os.environ", env, clear=True):
            assert send_message("hello") is False

    def test_logs_warning_when_no_credentials(self, caplog):
        import logging
        with patch.dict("os.environ", {}, clear=True):
            with caplog.at_level(logging.WARNING, logger="src.telegram_bot"):
                send_message("hello")
        assert any("credentials" in r.message.lower() for r in caplog.records)

    def test_posts_to_correct_url(self):
        mock_resp = MagicMock()
        mock_resp.ok = True
        with patch("src.telegram_bot.requests.post", return_value=mock_resp) as mock_post:
            with patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "mytoken", "TELEGRAM_CHAT_ID": "99"}):
                send_message("test")
        url_called = mock_post.call_args[0][0]
        assert "mytoken" in url_called
        assert "sendMessage" in url_called

    def test_passes_chat_id_and_text(self):
        mock_resp = MagicMock()
        mock_resp.ok = True
        with patch("src.telegram_bot.requests.post", return_value=mock_resp) as mock_post:
            with patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "42"}):
                send_message("hello world")
        payload = mock_post.call_args[1]["json"]
        assert payload["chat_id"] == "42"
        assert payload["text"] == "hello world"


# ---------------------------------------------------------------------------
# queue_message + flush_queue
# ---------------------------------------------------------------------------

class TestQueueAndFlush:
    def setup_method(self):
        tbot._message_queue.clear()

    def test_queue_message_adds_to_queue(self):
        queue_message("msg1")
        assert tbot._message_queue == ["msg1"]

    def test_queue_preserves_order(self):
        queue_message("first")
        queue_message("second")
        assert tbot._message_queue[0] == "first"
        assert tbot._message_queue[1] == "second"

    @patch("src.telegram_bot.time.sleep")
    @patch("src.telegram_bot.send_message", return_value=True)
    def test_flush_sends_all_messages(self, mock_send, mock_sleep):
        queue_message("a")
        queue_message("b")
        queue_message("c")
        flush_queue()
        assert mock_send.call_count == 3

    @patch("src.telegram_bot.time.sleep")
    @patch("src.telegram_bot.send_message", return_value=True)
    def test_flush_returns_sent_count(self, mock_send, mock_sleep):
        queue_message("a")
        queue_message("b")
        assert flush_queue() == 2

    @patch("src.telegram_bot.time.sleep")
    @patch("src.telegram_bot.send_message", return_value=True)
    def test_flush_clears_queue(self, mock_send, mock_sleep):
        queue_message("a")
        flush_queue()
        assert tbot._message_queue == []

    @patch("src.telegram_bot.time.sleep")
    @patch("src.telegram_bot.send_message", return_value=True)
    def test_flush_sleeps_after_each_send(self, mock_send, mock_sleep):
        queue_message("a")
        queue_message("b")
        flush_queue()
        assert mock_sleep.call_count == 2
        mock_sleep.assert_called_with(tbot._SEND_DELAY_SECONDS)

    @patch("src.telegram_bot.time.sleep")
    @patch("src.telegram_bot.send_message", return_value=True)
    def test_flush_empty_queue_returns_zero(self, mock_send, mock_sleep):
        assert flush_queue() == 0
        mock_send.assert_not_called()
        mock_sleep.assert_not_called()

    @patch("src.telegram_bot.time.sleep")
    @patch("src.telegram_bot.send_message", return_value=False)
    def test_failed_send_not_counted(self, mock_send, mock_sleep):
        queue_message("a")
        queue_message("b")
        assert flush_queue() == 0  # all failed

    @patch("src.telegram_bot.time.sleep")
    @patch("src.telegram_bot.send_message", side_effect=[True, False, True])
    def test_partial_failure_counted_correctly(self, mock_send, mock_sleep):
        queue_message("a")
        queue_message("b")
        queue_message("c")
        assert flush_queue() == 2  # first and third succeed

    @patch("src.telegram_bot.time.sleep")
    @patch("src.telegram_bot.send_message", return_value=True)
    def test_messages_sent_in_queue_order(self, mock_send, mock_sleep):
        queue_message("first")
        queue_message("second")
        flush_queue()
        assert mock_send.call_args_list[0] == call("first")
        assert mock_send.call_args_list[1] == call("second")


# ---------------------------------------------------------------------------
# End-to-end: L1 → L2 → expiry pipeline with mocked HTTP
# ---------------------------------------------------------------------------

class TestEndToEnd:
    def setup_method(self):
        tbot._message_queue.clear()

    @patch("src.telegram_bot.time.sleep")
    @patch("src.telegram_bot.requests.post")
    def test_full_alert_lifecycle(self, mock_post, mock_sleep):
        """Format L1, L2, and expiry alerts, queue all three, flush them."""
        mock_post.return_value.ok = True

        l1 = _l1_alert()
        l2 = _l2_result()
        exp = _expired_alert(status="EXPIRED", count=5)

        queue_message(format_level1_alert(l1))
        queue_message(format_level2_alert(l2))
        queue_message(format_expiry_alert(exp))

        with patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "1"}):
            sent = flush_queue()

        assert sent == 3
        assert mock_post.call_count == 3
        assert tbot._message_queue == []

        # Verify each message body contains the stock name
        bodies = [c[1]["json"]["text"] for c in mock_post.call_args_list]
        assert all("RELIANCE" in b for b in bodies)
        # L1 message has direction, L2 has entry close, expiry has reason
        assert "BULLISH" in bodies[0]
        assert "2450.5" in bodies[1]
        assert "5" in bodies[2]

    @patch("src.telegram_bot.time.sleep")
    @patch("src.telegram_bot.requests.post")
    def test_eod_expiry_message(self, mock_post, mock_sleep):
        mock_post.return_value.ok = True

        exp = _expired_alert(status="EXPIRED_EOD", count=2)
        queue_message(format_expiry_alert(exp))

        with patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "tok", "TELEGRAM_CHAT_ID": "1"}):
            flush_queue()

        body = mock_post.call_args[1]["json"]["text"]
        assert "EXPIRED_EOD" in body
        assert "end of day" in body
