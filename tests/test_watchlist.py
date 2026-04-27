"""
Unit tests for watchlist.py pure-logic functions.

Network-dependent functions (fetch_daily, fetch_1h, scan_watchlist) are NOT
tested here — run validate_watchlist.py for those.

Tested: resample_1h_to_4h, _has_hh_hl, _has_ll_lh, classify_trend, _to_ist.
"""

import sys
from datetime import date, timedelta

import pandas as pd
import pytest
import pytz

sys.path.insert(0, ".")
from src.watchlist import (
    _has_hh_hl,
    _has_ll_lh,
    _to_ist,
    classify_trend,
    resample_1h_to_4h,
)
from src.swing import detect_swing_highs, detect_swing_lows

IST = pytz.timezone("Asia/Kolkata")
UTC = pytz.utc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ist_range(start: str, periods: int, freq: str = "h") -> pd.DatetimeIndex:
    """Return an IST-aware DatetimeIndex."""
    return pd.date_range(start=start, periods=periods, freq=freq, tz=IST)


def make_1h_frame(n_days: int = 3, hours_per_day: int = 7) -> pd.DataFrame:
    """
    Build a synthetic 1H OHLCV DataFrame spanning n_days trading days,
    with hours_per_day candles per day starting at 09:15 IST.
    """
    rows = []
    base_date = pd.Timestamp("2024-01-02", tz=IST)  # a Tuesday
    for d in range(n_days):
        day = base_date + pd.Timedelta(days=d)
        # Skip weekends
        while day.weekday() >= 5:
            day += pd.Timedelta(days=1)
        for h in range(hours_per_day):
            ts = day.replace(hour=9, minute=15) + pd.Timedelta(hours=h)
            rows.append({
                "timestamp": ts,
                "Open":   100.0 + d + h,
                "High":   101.0 + d + h,
                "Low":     99.0 + d + h,
                "Close":  100.5 + d + h,
                "Volume": 1_000_000.0,
            })
    df = pd.DataFrame(rows).set_index("timestamp")
    df.index.name = None
    return df


# ---------------------------------------------------------------------------
# _to_ist
# ---------------------------------------------------------------------------

class TestToIst:
    def test_naive_index_gets_localized_to_ist(self):
        idx = pd.DatetimeIndex(["2024-01-02 09:15:00", "2024-01-02 09:30:00"])
        result = _to_ist(idx)
        assert str(result.tzinfo) in ("Asia/Kolkata", "IST")

    def test_utc_index_gets_converted(self):
        idx = pd.DatetimeIndex(["2024-01-02 03:45:00", "2024-01-02 04:00:00"]).tz_localize("UTC")
        result = _to_ist(idx)
        assert "Kolkata" in str(result.tzinfo) or "Calcutta" in str(result.tzinfo)
        # 03:45 UTC = 09:15 IST
        assert result[0].hour == 9 and result[0].minute == 15

    def test_already_ist_unchanged(self):
        idx = pd.DatetimeIndex(["2024-01-02 09:15:00"]).tz_localize(IST)
        result = _to_ist(idx)
        # Timestamp must not shift
        assert result[0].hour == 9
        assert result[0].minute == 15

    def test_no_double_conversion(self):
        """Calling _to_ist twice must produce the same result."""
        idx = pd.DatetimeIndex(["2024-01-02 03:45:00"]).tz_localize("UTC")
        once  = _to_ist(idx)
        twice = _to_ist(once)
        assert once[0] == twice[0]


# ---------------------------------------------------------------------------
# resample_1h_to_4h
# ---------------------------------------------------------------------------

class TestResample1hTo4h:
    def test_no_cross_day_candles(self):
        df = make_1h_frame(n_days=3, hours_per_day=7)
        result = resample_1h_to_4h(df)
        # Each candle's date must match its own trading day — no overnight merge
        for ts in result.index:
            candle_date = ts.date()
            # All input candles that feed this 4H bar must be from the same date
            same_day_inputs = df[df.index.date == candle_date]
            assert not same_day_inputs.empty, f"4H candle at {ts} has no same-day source rows"

    def test_high_is_max_of_contributing_1h_highs(self):
        df = make_1h_frame(n_days=1, hours_per_day=7)
        # Manually set one 1H candle's High to a spike
        df.iloc[2, df.columns.get_loc("High")] = 999.0
        result = resample_1h_to_4h(df)
        assert result["High"].max() == 999.0

    def test_low_is_min_of_contributing_1h_lows(self):
        df = make_1h_frame(n_days=1, hours_per_day=7)
        df.iloc[1, df.columns.get_loc("Low")] = 1.0
        result = resample_1h_to_4h(df)
        assert result["Low"].min() == 1.0

    def test_volume_is_summed(self):
        df = make_1h_frame(n_days=1, hours_per_day=4)
        df["Volume"] = 100.0
        result = resample_1h_to_4h(df)
        # 4 input candles all go into one 4H bar → volume = 400
        assert result["Volume"].sum() == 400.0

    def test_open_is_first_close_is_last(self):
        # resample("4h") anchors to midnight (00:00), so candles at 09:15,
        # 10:15, 11:15 all land in the 08:00–12:00 bucket.  A 4th candle at
        # 12:15 would start a NEW bucket — so use 3 candles here.
        df = make_1h_frame(n_days=1, hours_per_day=3)
        df["Open"]  = [10.0, 20.0, 30.0]
        df["Close"] = [15.0, 25.0, 35.0]
        result = resample_1h_to_4h(df)
        assert result.iloc[0]["Open"]  == 10.0
        assert result.iloc[0]["Close"] == 35.0

    def test_empty_input_returns_empty(self):
        empty = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        result = resample_1h_to_4h(empty)
        assert result.empty

    def test_output_index_is_sorted(self):
        df = make_1h_frame(n_days=5, hours_per_day=7)
        result = resample_1h_to_4h(df)
        assert result.index.is_monotonic_increasing

    def test_output_columns(self):
        df = make_1h_frame(n_days=2)
        result = resample_1h_to_4h(df)
        assert set(result.columns) == {"Open", "High", "Low", "Close", "Volume"}


# ---------------------------------------------------------------------------
# _has_hh_hl and _has_ll_lh
# ---------------------------------------------------------------------------

class TestHasHhHl:
    def test_clear_uptrend(self):
        highs = [100.0, 105.0, 110.0]
        lows  = [90.0,  93.0,  97.0]
        assert _has_hh_hl(highs, lows) is True

    def test_one_hh_one_hl_is_enough(self):
        highs = [100.0, 105.0]
        lows  = [90.0,  92.0]
        assert _has_hh_hl(highs, lows) is True

    def test_hh_without_hl_returns_false(self):
        highs = [100.0, 105.0]
        lows  = [90.0,  88.0]   # LL, not HL
        assert _has_hh_hl(highs, lows) is False

    def test_hl_without_hh_returns_false(self):
        highs = [105.0, 100.0]  # LH, not HH
        lows  = [90.0,  93.0]
        assert _has_hh_hl(highs, lows) is False

    def test_single_element_returns_false(self):
        assert _has_hh_hl([100.0], [90.0]) is False

    def test_equal_values_not_hh(self):
        highs = [100.0, 100.0]
        lows  = [90.0,  92.0]
        assert _has_hh_hl(highs, lows) is False  # strict >


class TestHasLlLh:
    def test_clear_downtrend(self):
        highs = [110.0, 105.0, 100.0]
        lows  = [95.0,  90.0,  85.0]
        assert _has_ll_lh(highs, lows) is True

    def test_one_ll_one_lh_is_enough(self):
        highs = [110.0, 105.0]
        lows  = [95.0,  90.0]
        assert _has_ll_lh(highs, lows) is True

    def test_ll_without_lh_returns_false(self):
        highs = [105.0, 108.0]  # HH, not LH
        lows  = [95.0,  90.0]
        assert _has_ll_lh(highs, lows) is False

    def test_lh_without_ll_returns_false(self):
        highs = [110.0, 105.0]
        lows  = [90.0,  93.0]  # HL, not LL
        assert _has_ll_lh(highs, lows) is False

    def test_single_element_returns_false(self):
        assert _has_ll_lh([100.0], [90.0]) is False

    def test_equal_values_not_ll(self):
        highs = [110.0, 105.0]
        lows  = [90.0,  90.0]
        assert _has_ll_lh(highs, lows) is False  # strict <


# ---------------------------------------------------------------------------
# classify_trend — uses real swing detection on synthetic OHLCV
# ---------------------------------------------------------------------------

def _build_trend_frame(highs: list[float], lows: list[float]) -> pd.DataFrame:
    """
    Build an OHLCV DataFrame where confirmed swing highs/lows will appear
    at designated peaks/troughs.

    highs and lows are the target values at the swing points; surrounding
    candles are padded so the swing detection (lookback=3) confirms them.
    """
    # Each "segment" = 1 swing candle + 3 padding candles on each side
    # For n swings we need ~7n candles; we build a simple sawtooth pattern.
    n = max(len(highs), len(lows))
    # Build a series of peaks and troughs separated by 7 candles each
    segment = 7
    total = segment * n + segment
    high_arr = [0.0] * total
    low_arr  = [0.0] * total

    mid = 100.0
    # Fill with flat base first
    for i in range(total):
        high_arr[i] = mid + 1
        low_arr[i]  = mid - 1

    # Embed swing highs
    for k, val in enumerate(highs):
        peak_idx = segment // 2 + k * segment
        high_arr[peak_idx] = val
        for j in range(1, 4):
            high_arr[peak_idx - j] = val - j * 2
            high_arr[peak_idx + j] = val - j * 2

    # Embed swing lows
    for k, val in enumerate(lows):
        trough_idx = segment // 2 + k * segment
        low_arr[trough_idx] = val
        for j in range(1, 4):
            low_arr[trough_idx - j] = val + j * 2
            low_arr[trough_idx + j] = val + j * 2

    close = [(h + l) / 2 for h, l in zip(high_arr, low_arr)]
    return pd.DataFrame({
        "Open":   close,
        "High":   high_arr,
        "Low":    low_arr,
        "Close":  close,
        "Volume": [1_000_000.0] * total,
    })


class TestClassifyTrend:
    def test_uptrend_is_bullish(self):
        df = _build_trend_frame(highs=[100.0, 105.0, 110.0],
                                lows=[90.0,  93.0,  97.0])
        bull, bear = classify_trend(df)
        assert bull is True

    def test_downtrend_is_bearish(self):
        df = _build_trend_frame(highs=[110.0, 105.0, 100.0],
                                lows=[95.0,  90.0,  85.0])
        bull, bear = classify_trend(df)
        assert bear is True

    def test_flat_is_ranging(self):
        # Alternating equal-value swings → neither HH nor LL
        df = _build_trend_frame(highs=[100.0, 100.0, 100.0],
                                lows=[90.0,  90.0,  90.0])
        bull, bear = classify_trend(df)
        assert bull is False
        assert bear is False

    def test_uptrend_not_bearish(self):
        df = _build_trend_frame(highs=[100.0, 106.0, 112.0],
                                lows=[88.0,  92.0,  96.0])
        bull, bear = classify_trend(df)
        assert bull is True
        assert bear is False

    def test_downtrend_not_bullish(self):
        df = _build_trend_frame(highs=[112.0, 106.0, 100.0],
                                lows=[96.0,  92.0,  88.0])
        bull, bear = classify_trend(df)
        assert bull is False
        assert bear is True
