"""
Unit tests for VWAP calculation using synthetic data with hand-computed answers.

All expected values are derived by hand so there is no ambiguity about
what the correct answer is.
"""

import sys
import math

import pandas as pd
import pytest
import pytz

sys.path.insert(0, ".")
from src.vwap import calculate_vwap

IST = pytz.timezone("Asia/Kolkata")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_5min_frame(rows: list[dict], date: str = "2024-01-02") -> pd.DataFrame:
    """
    Build a 5-min OHLCV DataFrame with an IST-aware index.

    Each row dict: {"time": "HH:MM", "H": float, "L": float, "C": float, "V": float}
    Open defaults to Close when absent.
    """
    records = []
    for r in rows:
        ts = pd.Timestamp(f"{date} {r['time']}").tz_localize(IST)
        records.append({
            "timestamp": ts,
            "Open":   r.get("O", r["C"]),
            "High":   r["H"],
            "Low":    r["L"],
            "Close":  r["C"],
            "Volume": r["V"],
        })
    df = pd.DataFrame(records).set_index("timestamp")
    df.index.name = None
    return df


def tp(h, l, c):
    """Typical price helper for hand-computing expected VWAP."""
    return (h + l + c) / 3


# ---------------------------------------------------------------------------
# Basic correctness
# ---------------------------------------------------------------------------

class TestVwapCorrectness:
    def test_single_candle_vwap_equals_typical_price(self):
        df = make_5min_frame([{"time": "09:15", "H": 102.0, "L": 98.0, "C": 100.0, "V": 1000.0}])
        vwap = calculate_vwap(df)
        expected = tp(102, 98, 100)  # = 100.0
        assert math.isclose(vwap.iloc[0], expected, rel_tol=1e-9)

    def test_two_candles_cumulative_weighted_average(self):
        # Candle 1: H=102 L=98 C=100 V=1000  → TP=100
        # Candle 2: H=106 L=102 C=104 V=2000 → TP=104
        # VWAP after c1 = (100×1000) / 1000 = 100.0
        # VWAP after c2 = (100×1000 + 104×2000) / 3000 = 308000/3000 ≈ 102.667
        df = make_5min_frame([
            {"time": "09:15", "H": 102.0, "L":  98.0, "C": 100.0, "V": 1000.0},
            {"time": "09:20", "H": 106.0, "L": 102.0, "C": 104.0, "V": 2000.0},
        ])
        vwap = calculate_vwap(df)
        assert math.isclose(vwap.iloc[0], 100.0, rel_tol=1e-9)
        expected_c2 = (tp(102, 98, 100) * 1000 + tp(106, 102, 104) * 2000) / 3000
        assert math.isclose(vwap.iloc[1], expected_c2, rel_tol=1e-9)

    def test_three_candles_running_cumulation(self):
        rows = [
            {"time": "09:15", "H": 101.0, "L":  99.0, "C": 100.0, "V": 500.0},
            {"time": "09:20", "H": 103.0, "L": 101.0, "C": 102.0, "V": 800.0},
            {"time": "09:25", "H": 105.0, "L": 103.0, "C": 104.0, "V": 1200.0},
        ]
        df = make_5min_frame(rows)
        vwap = calculate_vwap(df)

        # Hand-compute cumulative VWAP at each step
        tp1 = tp(101, 99, 100)
        tp2 = tp(103, 101, 102)
        tp3 = tp(105, 103, 104)
        cv1 = 500.0
        cv2 = cv1 + 800.0
        cv3 = cv2 + 1200.0
        ctpv1 = tp1 * 500
        ctpv2 = ctpv1 + tp2 * 800
        ctpv3 = ctpv2 + tp3 * 1200

        assert math.isclose(vwap.iloc[0], ctpv1 / cv1, rel_tol=1e-9)
        assert math.isclose(vwap.iloc[1], ctpv2 / cv2, rel_tol=1e-9)
        assert math.isclose(vwap.iloc[2], ctpv3 / cv3, rel_tol=1e-9)

    def test_equal_volumes_vwap_is_simple_average_of_typical_prices(self):
        # When all volumes are equal, VWAP = simple average of TPs
        rows = [
            {"time": "09:15", "H": 102.0, "L":  98.0, "C": 100.0, "V": 1000.0},
            {"time": "09:20", "H": 106.0, "L": 102.0, "C": 104.0, "V": 1000.0},
            {"time": "09:25", "H": 110.0, "L": 106.0, "C": 108.0, "V": 1000.0},
        ]
        df = make_5min_frame(rows)
        vwap = calculate_vwap(df)
        tp1 = tp(102, 98, 100)
        tp2 = tp(106, 102, 104)
        tp3 = tp(110, 106, 108)
        expected_final = (tp1 + tp2 + tp3) / 3
        assert math.isclose(vwap.iloc[2], expected_final, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# 09:15 anchor
# ---------------------------------------------------------------------------

class TestVwapAnchor:
    def test_pre_market_candles_are_nan(self):
        df = make_5min_frame([
            {"time": "09:00", "H": 110.0, "L": 90.0, "C": 100.0, "V": 5000.0},
            {"time": "09:10", "H": 112.0, "L": 92.0, "C": 102.0, "V": 3000.0},
            {"time": "09:15", "H": 101.0, "L":  99.0, "C": 100.0, "V": 1000.0},
        ])
        vwap = calculate_vwap(df)
        assert math.isnan(vwap.iloc[0])  # 09:00 — NaN
        assert math.isnan(vwap.iloc[1])  # 09:10 — NaN
        assert not math.isnan(vwap.iloc[2])  # 09:15 — valid

    def test_pre_market_candles_do_not_affect_vwap_value(self):
        # Huge volume pre-market should have zero effect on VWAP
        df = make_5min_frame([
            {"time": "09:05", "H": 200.0, "L": 50.0, "C": 125.0, "V": 999_999_999.0},
            {"time": "09:15", "H": 102.0, "L":  98.0, "C": 100.0, "V": 1000.0},
        ])
        vwap = calculate_vwap(df)
        expected = tp(102, 98, 100)
        assert math.isclose(vwap.iloc[1], expected, rel_tol=1e-9)

    def test_vwap_at_0915_equals_that_candles_typical_price(self):
        df = make_5min_frame([
            {"time": "09:15", "H": 105.0, "L": 95.0, "C": 100.0, "V": 2000.0},
            {"time": "09:20", "H": 108.0, "L": 98.0, "C": 103.0, "V": 3000.0},
        ])
        vwap = calculate_vwap(df)
        assert math.isclose(vwap.iloc[0], tp(105, 95, 100), rel_tol=1e-9)

    def test_no_carry_over_between_days_when_called_separately(self):
        # Call calculate_vwap on day1 slice, then day2 slice — each resets
        day1 = make_5min_frame([
            {"time": "09:15", "H": 102.0, "L": 98.0, "C": 100.0, "V": 1000.0},
            {"time": "09:20", "H": 104.0, "L": 100.0, "C": 102.0, "V": 1000.0},
        ], date="2024-01-02")
        day2 = make_5min_frame([
            {"time": "09:15", "H": 112.0, "L": 108.0, "C": 110.0, "V": 500.0},
        ], date="2024-01-03")
        vwap1 = calculate_vwap(day1)
        vwap2 = calculate_vwap(day2)
        # Day 2 VWAP at 09:15 must equal its own TP, not carry day1 cumulation
        assert math.isclose(vwap2.iloc[0], tp(112, 108, 110), rel_tol=1e-9)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestVwapEdgeCases:
    def test_empty_dataframe_returns_empty_series(self):
        # Build an empty DataFrame with the expected columns directly
        idx = pd.DatetimeIndex([], tz=IST)
        df = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"], index=idx)
        result = calculate_vwap(df)
        assert result.empty

    def test_zero_volume_candle_produces_nan(self):
        df = make_5min_frame([
            {"time": "09:15", "H": 101.0, "L": 99.0, "C": 100.0, "V": 0.0},
        ])
        vwap = calculate_vwap(df)
        assert math.isnan(vwap.iloc[0])

    def test_zero_volume_followed_by_nonzero_recovers(self):
        df = make_5min_frame([
            {"time": "09:15", "H": 101.0, "L":  99.0, "C": 100.0, "V": 0.0},
            {"time": "09:20", "H": 103.0, "L": 101.0, "C": 102.0, "V": 1000.0},
        ])
        vwap = calculate_vwap(df)
        assert math.isnan(vwap.iloc[0])
        # Cumulative volume at candle 2 = 0 + 1000 = 1000 — valid
        expected = tp(103, 101, 102)
        assert math.isclose(vwap.iloc[1], expected, rel_tol=1e-9)

    def test_missing_column_returns_all_nan(self):
        df = make_5min_frame([
            {"time": "09:15", "H": 102.0, "L": 98.0, "C": 100.0, "V": 1000.0},
        ])
        df = df.drop(columns=["Volume"])
        vwap = calculate_vwap(df)
        assert vwap.isna().all()

    def test_output_index_matches_input_index(self):
        df = make_5min_frame([
            {"time": "09:15", "H": 102.0, "L": 98.0, "C": 100.0, "V": 1000.0},
            {"time": "09:20", "H": 104.0, "L": 100.0, "C": 102.0, "V": 1000.0},
        ])
        vwap = calculate_vwap(df)
        assert list(vwap.index) == list(df.index)

    def test_all_candles_before_0915_returns_all_nan(self):
        df = make_5min_frame([
            {"time": "08:00", "H": 101.0, "L": 99.0, "C": 100.0, "V": 500.0},
            {"time": "08:05", "H": 102.0, "L": 100.0, "C": 101.0, "V": 300.0},
        ])
        vwap = calculate_vwap(df)
        assert vwap.isna().all()

    def test_vwap_is_monotonically_between_low_and_high(self):
        # VWAP must always lie within the day's traded range
        rows = [
            {"time": "09:15", "H": 105.0, "L":  95.0, "C": 100.0, "V": 1000.0},
            {"time": "09:20", "H": 108.0, "L":  98.0, "C": 103.0, "V": 2000.0},
            {"time": "09:25", "H": 102.0, "L":  94.0, "C":  97.0, "V": 1500.0},
            {"time": "09:30", "H": 110.0, "L": 100.0, "C": 106.0, "V": 3000.0},
        ]
        df = make_5min_frame(rows)
        vwap = calculate_vwap(df)
        day_low  = df["Low"].min()
        day_high = df["High"].max()
        for v in vwap.dropna():
            assert day_low <= v <= day_high, f"VWAP {v} outside day range [{day_low}, {day_high}]"
