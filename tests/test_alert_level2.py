"""
Unit tests for Level 2 alert engine.

All tests use synthetic 5-min OHLCV + RSI + VWAP data with hand-computed
correct answers. No network calls.
"""

import sys
import math
from datetime import date

import pandas as pd
import pytest
import pytz

sys.path.insert(0, ".")
from src.alert_level2 import check_level2_conditions, scan_level2
from config import LEVEL2_EXPIRY_CANDLES, VOLUME_SMA_PERIOD

IST = pytz.timezone("Asia/Kolkata")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ts(hhmm: str, date_str: str = "2024-01-15") -> pd.Timestamp:
    return pd.Timestamp(f"{date_str} {hhmm}").tz_localize(IST)


def make_5min(rows: list[dict]) -> pd.DataFrame:
    """
    Build a 5-min OHLCV DataFrame.
    Row keys: time (HH:MM), O, H, L, C, V.  O defaults to C.
    """
    records = []
    for r in rows:
        records.append({
            "timestamp": _ts(r["time"]),
            "Open":   r.get("O", r["C"]),
            "High":   r["H"],
            "Low":    r["L"],
            "Close":  r["C"],
            "Volume": float(r["V"]),
        })
    return pd.DataFrame(records).set_index("timestamp")


def flat_series(n: int, val: float, base_time: str = "09:15") -> pd.Series:
    """Constant Series of length n with an IST DatetimeIndex."""
    idx = pd.date_range(_ts(base_time), periods=n, freq="5min", tz=IST)
    return pd.Series([val] * n, index=idx)


def make_alert(direction: str = "BULLISH", timestamp: str = "09:15") -> dict:
    return {
        "stock":     "TEST",
        "direction": direction,
        "timeframe": "15min",
        "timestamp": str(_ts(timestamp)),
        "status":    "ACTIVE",
        "expiry_candle_count": 0,
        "rsi_low_1": 30.0, "rsi_low_2": 38.0, "rsi_gap": 8.0,
        "price_low_1": 100.0, "price_low_2": 95.0,
        "volume_declining": True,
    }


# ---------------------------------------------------------------------------
# check_level2_conditions — bullish
# ---------------------------------------------------------------------------

class TestCheckBullish:
    def _setup(self, close, prev_high, rsi_val, vol, vol_avg, vwap_val):
        """Build minimal single-row supporting structures."""
        df = make_5min([
            {"time": "09:15", "H": prev_high, "L": prev_high - 2, "C": prev_high - 1, "V": vol_avg},
            {"time": "09:20", "H": close + 1, "L": close - 1,     "C": close,          "V": vol},
        ])
        rsi  = pd.Series([float("nan"), rsi_val], index=df.index)
        vwap = pd.Series([float("nan"), vwap_val], index=df.index)
        vsma = pd.Series([float("nan"), vol_avg],  index=df.index)
        return df, rsi, vwap, vsma

    def test_all_conditions_met(self):
        df, rsi, vwap, vsma = self._setup(
            close=105, prev_high=103, rsi_val=55, vol=2000, vol_avg=1000, vwap_val=102
        )
        assert check_level2_conditions(1, df, rsi, vwap, vsma, "BULLISH") is True

    def test_close_not_above_prev_high(self):
        df, rsi, vwap, vsma = self._setup(
            close=102, prev_high=103, rsi_val=55, vol=2000, vol_avg=1000, vwap_val=100
        )
        assert check_level2_conditions(1, df, rsi, vwap, vsma, "BULLISH") is False

    def test_rsi_above_70_fails(self):
        df, rsi, vwap, vsma = self._setup(
            close=105, prev_high=103, rsi_val=71, vol=2000, vol_avg=1000, vwap_val=102
        )
        assert check_level2_conditions(1, df, rsi, vwap, vsma, "BULLISH") is False

    def test_rsi_exactly_70_fails(self):
        # must be < 70 (strict)
        df, rsi, vwap, vsma = self._setup(
            close=105, prev_high=103, rsi_val=70, vol=2000, vol_avg=1000, vwap_val=102
        )
        assert check_level2_conditions(1, df, rsi, vwap, vsma, "BULLISH") is False

    def test_volume_not_above_sma_fails(self):
        df, rsi, vwap, vsma = self._setup(
            close=105, prev_high=103, rsi_val=55, vol=900, vol_avg=1000, vwap_val=102
        )
        assert check_level2_conditions(1, df, rsi, vwap, vsma, "BULLISH") is False

    def test_close_below_vwap_fails(self):
        df, rsi, vwap, vsma = self._setup(
            close=105, prev_high=103, rsi_val=55, vol=2000, vol_avg=1000, vwap_val=110
        )
        assert check_level2_conditions(1, df, rsi, vwap, vsma, "BULLISH") is False

    def test_nan_rsi_fails_gracefully(self):
        df, rsi, vwap, vsma = self._setup(
            close=105, prev_high=103, rsi_val=55, vol=2000, vol_avg=1000, vwap_val=102
        )
        rsi.iloc[1] = float("nan")
        assert check_level2_conditions(1, df, rsi, vwap, vsma, "BULLISH") is False

    def test_nan_vol_sma_fails_gracefully(self):
        df, rsi, vwap, vsma = self._setup(
            close=105, prev_high=103, rsi_val=55, vol=2000, vol_avg=1000, vwap_val=102
        )
        vsma.iloc[1] = float("nan")
        assert check_level2_conditions(1, df, rsi, vwap, vsma, "BULLISH") is False

    def test_idx_zero_fails(self):
        df, rsi, vwap, vsma = self._setup(
            close=105, prev_high=103, rsi_val=55, vol=2000, vol_avg=1000, vwap_val=102
        )
        assert check_level2_conditions(0, df, rsi, vwap, vsma, "BULLISH") is False


# ---------------------------------------------------------------------------
# check_level2_conditions — bearish
# ---------------------------------------------------------------------------

class TestCheckBearish:
    def _setup(self, close, prev_low, rsi_val, vol, vol_avg, vwap_val):
        df = make_5min([
            {"time": "09:15", "H": prev_low + 2, "L": prev_low, "C": prev_low + 1, "V": vol_avg},
            {"time": "09:20", "H": close + 1,   "L": close - 1, "C": close,        "V": vol},
        ])
        rsi  = pd.Series([float("nan"), rsi_val], index=df.index)
        vwap = pd.Series([float("nan"), vwap_val], index=df.index)
        vsma = pd.Series([float("nan"), vol_avg],  index=df.index)
        return df, rsi, vwap, vsma

    def test_all_conditions_met(self):
        df, rsi, vwap, vsma = self._setup(
            close=95, prev_low=97, rsi_val=45, vol=2000, vol_avg=1000, vwap_val=100
        )
        assert check_level2_conditions(1, df, rsi, vwap, vsma, "BEARISH") is True

    def test_close_not_below_prev_low_fails(self):
        df, rsi, vwap, vsma = self._setup(
            close=98, prev_low=97, rsi_val=45, vol=2000, vol_avg=1000, vwap_val=100
        )
        assert check_level2_conditions(1, df, rsi, vwap, vsma, "BEARISH") is False

    def test_rsi_below_30_fails(self):
        df, rsi, vwap, vsma = self._setup(
            close=95, prev_low=97, rsi_val=29, vol=2000, vol_avg=1000, vwap_val=100
        )
        assert check_level2_conditions(1, df, rsi, vwap, vsma, "BEARISH") is False

    def test_rsi_exactly_30_fails(self):
        df, rsi, vwap, vsma = self._setup(
            close=95, prev_low=97, rsi_val=30, vol=2000, vol_avg=1000, vwap_val=100
        )
        assert check_level2_conditions(1, df, rsi, vwap, vsma, "BEARISH") is False

    def test_close_above_vwap_fails(self):
        df, rsi, vwap, vsma = self._setup(
            close=95, prev_low=97, rsi_val=45, vol=2000, vol_avg=1000, vwap_val=90
        )
        assert check_level2_conditions(1, df, rsi, vwap, vsma, "BEARISH") is False


# ---------------------------------------------------------------------------
# scan_level2
# ---------------------------------------------------------------------------

def _make_scan_frame(
    trigger_at_offset: int | None,
    direction: str = "BULLISH",
    n_post: int = 6,
    l1_time: str = "09:30",
) -> tuple[pd.DataFrame, pd.Series, dict]:
    """
    Build a 5-min DataFrame where:
      - n_post candles exist after l1_time
      - if trigger_at_offset is not None, that candle (0-based from l1_time+1)
        satisfies all Level 2 conditions
      - all other candles FAIL at least one condition
    """
    # Build enough candles for vol-SMA warm-up, all strictly before l1_time.
    # Anchor backwards so no pre-row timestamp overlaps the post-L1 window.
    n_pre = VOLUME_SMA_PERIOD + 5
    base_l1 = pd.Timestamp(f"2024-01-15 {l1_time}").tz_localize(IST)
    pre_rows = []
    for i in range(n_pre):
        t = base_l1 - pd.Timedelta(minutes=5 * (n_pre - i))
        # Alternate 101/99 so RSI history has both gains and losses.
        # i=24 (last pre-row) is even → close=101; gives RSI ~60 for bullish
        # trigger and ~36 for bearish trigger — comfortably within bounds.
        close_val = 101.0 if i % 2 == 0 else 99.0
        pre_rows.append({
            "timestamp": t,
            "Open":   close_val, "High":  102.0, "Low":   98.0,
            "Close":  close_val, "Volume": 1000.0,
        })

    # Post-L1 candles
    base_ts = pd.Timestamp(f"2024-01-15 {l1_time}").tz_localize(IST)
    post_rows = []
    for i in range(n_post):
        ts = base_ts + pd.Timedelta(minutes=5 * (i + 1))
        if direction == "BULLISH" and i == trigger_at_offset:
            # Satisfies all bullish conditions:
            # close(105) > prev_high(102), RSI=55 <70, vol>sma, close>vwap(100)
            row = {"timestamp": ts, "Open": 103.0, "High": 106.0, "Low": 103.0,
                   "Close": 105.0, "Volume": 3000.0}
        elif direction == "BEARISH" and i == trigger_at_offset:
            # Satisfies all bearish conditions:
            # close(95) < prev_low(98), RSI=45 >30, vol>sma, close<vwap(100)
            row = {"timestamp": ts, "Open": 99.0, "High": 99.0, "Low": 94.0,
                   "Close": 95.0, "Volume": 3000.0}
        else:
            # Fails: close stays flat, not above prev high / below prev low
            row = {"timestamp": ts, "Open": 100.0, "High": 101.0, "Low": 99.0,
                   "Close": 100.0, "Volume": 500.0}
        post_rows.append(row)

    all_rows = pre_rows + post_rows
    df = pd.DataFrame(all_rows).set_index("timestamp")

    # Flat VWAP just below 102 — bullish trigger (105) will be above it,
    # bearish trigger (95) will be below it
    vwap = pd.Series(100.0, index=df.index)

    alert = make_alert(direction=direction, timestamp=l1_time)
    return df, vwap, alert


class TestScanLevel2:
    def test_triggers_on_first_qualifying_candle(self):
        df, vwap, alert = _make_scan_frame(trigger_at_offset=0, direction="BULLISH")
        result = scan_level2(alert, df, vwap)
        assert result is not None
        assert result["status"] == "TRIGGERED"
        assert result["direction"] == "BULLISH"

    def test_triggers_on_second_candle_when_first_fails(self):
        df, vwap, alert = _make_scan_frame(trigger_at_offset=1, direction="BULLISH")
        result = scan_level2(alert, df, vwap)
        assert result is not None
        # Timestamp should be the second post-L1 candle
        base_ts = pd.Timestamp("2024-01-15 09:30", tz=IST)
        expected_ts = base_ts + pd.Timedelta(minutes=10)
        assert pd.Timestamp(result["timestamp"]) == expected_ts

    def test_returns_none_when_no_trigger_within_expiry(self):
        # trigger_at_offset=None → no candle ever qualifies
        df, vwap, alert = _make_scan_frame(trigger_at_offset=None, direction="BULLISH")
        result = scan_level2(alert, df, vwap)
        assert result is None

    def test_expires_after_level2_expiry_candles(self):
        # Trigger exists but at offset LEVEL2_EXPIRY_CANDLES (0-based) → just outside window
        df, vwap, alert = _make_scan_frame(
            trigger_at_offset=LEVEL2_EXPIRY_CANDLES, direction="BULLISH", n_post=LEVEL2_EXPIRY_CANDLES + 2
        )
        result = scan_level2(alert, df, vwap)
        assert result is None

    def test_triggers_at_last_valid_candle(self):
        # Trigger at offset LEVEL2_EXPIRY_CANDLES - 1 (last allowed candle, 0-based)
        df, vwap, alert = _make_scan_frame(
            trigger_at_offset=LEVEL2_EXPIRY_CANDLES - 1, direction="BULLISH",
            n_post=LEVEL2_EXPIRY_CANDLES + 1,
        )
        result = scan_level2(alert, df, vwap)
        assert result is not None

    def test_bearish_trigger(self):
        df, vwap, alert = _make_scan_frame(trigger_at_offset=0, direction="BEARISH")
        result = scan_level2(alert, df, vwap)
        assert result is not None
        assert result["direction"] == "BEARISH"

    def test_payload_fields_complete(self):
        df, vwap, alert = _make_scan_frame(trigger_at_offset=0, direction="BULLISH")
        result = scan_level2(alert, df, vwap)
        assert result is not None
        for field in ("stock", "direction", "entry_close", "volume", "volume_20sma",
                      "vwap", "vwap_status", "rsi_5min", "timestamp",
                      "divergence_timeframe", "level1_timestamp", "status"):
            assert field in result, f"Missing field: {field}"

    def test_vwap_status_above_for_bullish(self):
        df, vwap, alert = _make_scan_frame(trigger_at_offset=0, direction="BULLISH")
        result = scan_level2(alert, df, vwap)
        assert result["vwap_status"] == "ABOVE"

    def test_vwap_status_below_for_bearish(self):
        df, vwap, alert = _make_scan_frame(trigger_at_offset=0, direction="BEARISH")
        result = scan_level2(alert, df, vwap)
        assert result["vwap_status"] == "BELOW"

    def test_empty_dataframe_returns_none(self):
        alert = make_alert()
        df = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        vwap = pd.Series(dtype=float)
        assert scan_level2(alert, df, vwap) is None

    def test_no_candles_after_l1_timestamp_returns_none(self):
        # All candles are before the alert timestamp
        df, vwap, alert = _make_scan_frame(trigger_at_offset=0, direction="BULLISH")
        # Move alert timestamp to after all candles
        future_ts = df.index[-1] + pd.Timedelta(minutes=30)
        alert["timestamp"] = str(future_ts)
        assert scan_level2(alert, df, vwap) is None
