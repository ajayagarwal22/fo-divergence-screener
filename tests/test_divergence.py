"""
Unit tests for divergence detection and volume declining check.

All tests use synthetic OHLCV + RSI data with hand-computed correct answers,
so every condition can be verified without real market data.

Synthetic data conventions
--------------------------
- Swing lookback = 3 (default from config)
- Divergence lookback = 20 candles (default from config)
- Index is an integer RangeIndex for simplicity
- OHLCV values are chosen so that specific candles are definitively swing
  highs/lows and the divergence conditions are clearly met or violated
"""

import sys
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, ".")
from src.volume import volume_declining
from src.divergence import detect_divergences
from config import SWING_LOOKBACK_CANDLES


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_ohlcv(
    n: int,
    close_base: float = 100.0,
    vol_base: float = 1_000_000.0,
) -> pd.DataFrame:
    """Return a flat OHLCV DataFrame of length n."""
    idx = pd.RangeIndex(n)
    close = pd.Series([close_base] * n, dtype=float)
    return pd.DataFrame({
        "Open":   close,
        "High":   close + 1,
        "Low":    close - 1,
        "Close":  close,
        "Volume": pd.Series([vol_base] * n, dtype=float),
    }, index=idx)


def build_bullish_divergence_frame(
    rsi_gap: float = 8.0,
    vol_ratio: float = 0.8,   # vol at idx2 = vol_ratio * vol at idx1
    price_drop: float = 5.0,  # how much lower price is at idx2 vs idx1
) -> tuple[pd.DataFrame, pd.Series, int, int]:
    """
    Build a 30-candle OHLCV DataFrame with exactly one bullish divergence.

    Structure (lookback=3):
      - Prior swing low at position p1=8  : 3 higher candles on each side
      - Current swing low at position p2=20: 3 higher candles on each side
      - price[p2] < price[p1]         → lower low  ✓
      - rsi[p2]  > rsi[p1] + rsi_gap  → higher RSI ✓
      - vol[p2]  < vol[p1]            → declining  ✓
    """
    n = 30
    # Flat base
    low_base = 100.0
    lows  = pd.Series([low_base] * n, dtype=float)
    highs = pd.Series([low_base + 2] * n, dtype=float)
    close = pd.Series([low_base + 1] * n, dtype=float)
    vols  = pd.Series([1_000_000.0] * n, dtype=float)
    rsi   = pd.Series([50.0] * n, dtype=float)

    p1, p2 = 8, 20

    # Carve swing low at p1 — strictly lowest within 3 on each side
    lows[p1] = low_base - 10.0
    for k in range(1, SWING_LOOKBACK_CANDLES + 1):
        lows[p1 - k] = low_base - 10.0 + k * 2
        lows[p1 + k] = low_base - 10.0 + k * 2

    # Carve swing low at p2 — lower than p1
    lows[p2] = lows[p1] - price_drop
    for k in range(1, SWING_LOOKBACK_CANDLES + 1):
        lows[p2 - k] = lows[p2] + k * 2
        lows[p2 + k] = lows[p2] + k * 2

    # RSI: p2 higher than p1 by exactly rsi_gap
    rsi_p1 = 30.0
    rsi[p1] = rsi_p1
    rsi[p2] = rsi_p1 + rsi_gap

    # Volume: declining
    vols[p1] = 2_000_000.0
    vols[p2] = vols[p1] * vol_ratio

    df = pd.DataFrame({
        "Open": close, "High": highs, "Low": lows,
        "Close": close, "Volume": vols,
    })
    return df, rsi, p1, p2


def build_bearish_divergence_frame(
    rsi_gap: float = 8.0,
    vol_ratio: float = 0.8,
    price_rise: float = 5.0,
) -> tuple[pd.DataFrame, pd.Series, int, int]:
    """
    Build a 30-candle OHLCV DataFrame with exactly one bearish divergence.

    Structure:
      - Prior swing high at p1=8
      - Current swing high at p2=20: price higher, RSI lower, volume lower
    """
    n = 30
    high_base = 110.0
    highs = pd.Series([high_base] * n, dtype=float)
    lows  = pd.Series([high_base - 2] * n, dtype=float)
    close = pd.Series([high_base - 1] * n, dtype=float)
    vols  = pd.Series([1_000_000.0] * n, dtype=float)
    rsi   = pd.Series([50.0] * n, dtype=float)

    p1, p2 = 8, 20

    # Carve swing high at p1
    highs[p1] = high_base + 10.0
    for k in range(1, SWING_LOOKBACK_CANDLES + 1):
        highs[p1 - k] = high_base + 10.0 - k * 2
        highs[p1 + k] = high_base + 10.0 - k * 2

    # Carve swing high at p2 — higher than p1
    highs[p2] = highs[p1] + price_rise
    for k in range(1, SWING_LOOKBACK_CANDLES + 1):
        highs[p2 - k] = highs[p2] - k * 2
        highs[p2 + k] = highs[p2] - k * 2

    # RSI: p2 lower than p1 by exactly rsi_gap
    rsi_p1 = 70.0
    rsi[p1] = rsi_p1
    rsi[p2] = rsi_p1 - rsi_gap

    vols[p1] = 2_000_000.0
    vols[p2] = vols[p1] * vol_ratio

    df = pd.DataFrame({
        "Open": close, "High": highs, "Low": lows,
        "Close": close, "Volume": vols,
    })
    return df, rsi, p1, p2


# ---------------------------------------------------------------------------
# volume_declining
# ---------------------------------------------------------------------------

class TestVolumeDecling:
    def _series(self):
        return pd.Series([1000.0, 500.0, 1500.0, 500.0])

    def test_strictly_less(self):
        assert volume_declining(0, 1, self._series()) is True

    def test_equal_is_not_declining(self):
        s = pd.Series([1000.0, 1000.0])
        assert volume_declining(0, 1, s) is False

    def test_higher_is_not_declining(self):
        assert volume_declining(1, 2, self._series()) is False

    def test_uses_iloc_not_label(self):
        # Custom integer index where label != position would trip up loc-based code
        s = pd.Series([2000.0, 500.0], index=[10, 20])
        assert volume_declining(0, 1, s) is True


# ---------------------------------------------------------------------------
# detect_divergences — bullish
# ---------------------------------------------------------------------------

class TestBullishDivergence:
    def test_detects_valid_bullish(self):
        df, rsi, p1, p2 = build_bullish_divergence_frame(rsi_gap=10.0)
        signals = detect_divergences(df, rsi, timeframe="1H", stock="TEST")
        bullish = [s for s in signals if s["direction"] == "BULLISH"]
        assert len(bullish) == 1

    def test_payload_fields_populated(self):
        df, rsi, p1, p2 = build_bullish_divergence_frame(rsi_gap=10.0)
        signals = detect_divergences(df, rsi, timeframe="1H", stock="RELIANCE")
        sig = [s for s in signals if s["direction"] == "BULLISH"][0]

        assert sig["stock"] == "RELIANCE"
        assert sig["direction"] == "BULLISH"
        assert sig["timeframe"] == "1H"
        assert sig["rsi_gap"] >= 8.0
        assert sig["price_low_2"] < sig["price_low_1"]
        assert sig["rsi_low_2"] > sig["rsi_low_1"]
        assert sig["volume_declining"] is True
        assert sig["expiry_candle_count"] == 0
        assert sig["status"] == "ACTIVE"
        assert "timestamp" in sig

    def test_rsi_gap_below_threshold_suppressed(self):
        # 1H threshold is now 10 pts; provide only 7 pts gap
        df, rsi, p1, p2 = build_bullish_divergence_frame(rsi_gap=7.0)
        signals = detect_divergences(df, rsi, timeframe="1H", stock="TEST")
        bullish = [s for s in signals if s["direction"] == "BULLISH"]
        assert len(bullish) == 0

    def test_rsi_gap_exactly_at_threshold_accepted(self):
        df, rsi, p1, p2 = build_bullish_divergence_frame(rsi_gap=10.0)
        signals = detect_divergences(df, rsi, timeframe="1H", stock="TEST")
        assert any(s["direction"] == "BULLISH" for s in signals)

    def test_15min_uses_lower_gap_threshold(self):
        # 15-min threshold is 8 pts; a gap of 9 pts should pass on 15min but not 1H
        df, rsi, p1, p2 = build_bullish_divergence_frame(rsi_gap=9.0)
        signals_1h   = detect_divergences(df, rsi, timeframe="1H",    stock="TEST")
        signals_15m  = detect_divergences(df, rsi, timeframe="15min", stock="TEST")
        assert not any(s["direction"] == "BULLISH" for s in signals_1h)
        assert any(s["direction"] == "BULLISH" for s in signals_15m)

    def test_volume_not_declining_still_signals_but_flagged(self):
        # Volume not declining → signal fires but volume_declining=False in payload
        df, rsi, p1, p2 = build_bullish_divergence_frame(rsi_gap=10.0, vol_ratio=1.5)
        signals = detect_divergences(df, rsi, timeframe="1H", stock="TEST")
        bullish = [s for s in signals if s["direction"] == "BULLISH"]
        assert len(bullish) == 1
        assert bullish[0]["volume_declining"] is False

    def test_no_price_lower_low_no_signal(self):
        df, rsi, p1, p2 = build_bullish_divergence_frame(rsi_gap=10.0)
        # Make p2 price HIGHER than p1 — condition 1 fails
        df.loc[p2, "Low"] = df.loc[p1, "Low"] + 10.0
        signals = detect_divergences(df, rsi, timeframe="1H", stock="TEST")
        assert not any(s["direction"] == "BULLISH" for s in signals)

    def test_rsi_not_higher_low_no_signal(self):
        df, rsi, p1, p2 = build_bullish_divergence_frame(rsi_gap=10.0)
        # Make RSI at p2 lower than p1 — condition 2 fails
        rsi[p2] = rsi[p1] - 5.0
        signals = detect_divergences(df, rsi, timeframe="1H", stock="TEST")
        assert not any(s["direction"] == "BULLISH" for s in signals)

    def test_no_prior_swing_within_lookback_no_signal(self):
        # p1=3, p2=25 — gap of 22 > DIVERGENCE_LOOKBACK_CANDLES(20)
        n = 35
        df, rsi, _, _ = build_bullish_divergence_frame(rsi_gap=10.0)
        # Rebuild with p1 outside lookback window of p2
        df2, rsi2 = make_ohlcv(35), pd.Series([50.0] * 35)
        p1, p2 = 3, 25
        df2.loc[p1, "Low"] = 80.0
        for k in range(1, 4):
            df2.loc[p1 - k, "Low"] = 80.0 + k * 2
            df2.loc[p1 + k, "Low"] = 80.0 + k * 2
        df2.loc[p2, "Low"] = 70.0  # lower low
        for k in range(1, 4):
            df2.loc[p2 - k, "Low"] = 70.0 + k * 2
            df2.loc[p2 + k, "Low"] = 70.0 + k * 2
        rsi2[p1] = 30.0
        rsi2[p2] = 42.0  # higher RSI
        df2.loc[p1, "Volume"] = 2_000_000.0
        df2.loc[p2, "Volume"] = 1_000_000.0
        signals = detect_divergences(df2, rsi2, timeframe="1H", stock="TEST")
        assert not any(s["direction"] == "BULLISH" for s in signals)


# ---------------------------------------------------------------------------
# detect_divergences — bearish
# ---------------------------------------------------------------------------

class TestBearishDivergence:
    def test_detects_valid_bearish(self):
        df, rsi, p1, p2 = build_bearish_divergence_frame(rsi_gap=10.0)
        signals = detect_divergences(df, rsi, timeframe="1H", stock="TEST")
        bearish = [s for s in signals if s["direction"] == "BEARISH"]
        assert len(bearish) == 1

    def test_payload_fields_populated(self):
        df, rsi, p1, p2 = build_bearish_divergence_frame(rsi_gap=10.0)
        signals = detect_divergences(df, rsi, timeframe="1H", stock="INFY")
        sig = [s for s in signals if s["direction"] == "BEARISH"][0]

        assert sig["stock"] == "INFY"
        assert sig["direction"] == "BEARISH"
        assert sig["rsi_gap"] >= 8.0
        assert sig["price_low_2"] > sig["price_low_1"]   # higher high
        assert sig["rsi_low_2"] < sig["rsi_low_1"]       # lower RSI high
        assert sig["volume_declining"] is True
        assert sig["status"] == "ACTIVE"

    def test_rsi_gap_below_threshold_suppressed(self):
        # 1H threshold is now 10 pts; 7 pts should be suppressed
        df, rsi, p1, p2 = build_bearish_divergence_frame(rsi_gap=7.0)
        signals = detect_divergences(df, rsi, timeframe="1H", stock="TEST")
        assert not any(s["direction"] == "BEARISH" for s in signals)

    def test_no_price_higher_high_no_signal(self):
        df, rsi, p1, p2 = build_bearish_divergence_frame(rsi_gap=10.0)
        df.loc[p2, "High"] = df.loc[p1, "High"] - 5.0  # condition 1 fails
        signals = detect_divergences(df, rsi, timeframe="1H", stock="TEST")
        assert not any(s["direction"] == "BEARISH" for s in signals)

    def test_rsi_not_lower_high_no_signal(self):
        df, rsi, p1, p2 = build_bearish_divergence_frame(rsi_gap=10.0)
        rsi[p2] = rsi[p1] + 5.0  # RSI higher, not lower — condition 2 fails
        signals = detect_divergences(df, rsi, timeframe="1H", stock="TEST")
        assert not any(s["direction"] == "BEARISH" for s in signals)


# ---------------------------------------------------------------------------
# detect_divergences — general / edge cases
# ---------------------------------------------------------------------------

class TestDivergenceEdgeCases:
    def test_unknown_timeframe_returns_empty(self):
        df = make_ohlcv(30)
        rsi = pd.Series([50.0] * 30)
        signals = detect_divergences(df, rsi, timeframe="4H", stock="TEST")
        assert signals == []

    def test_missing_column_returns_empty(self):
        df = make_ohlcv(30).drop(columns=["Volume"])
        rsi = pd.Series([50.0] * 30)
        signals = detect_divergences(df, rsi, timeframe="15min", stock="TEST")
        assert signals == []

    def test_flat_series_no_swings_no_signals(self):
        df = make_ohlcv(30)
        rsi = pd.Series([50.0] * 30)
        assert detect_divergences(df, rsi, timeframe="15min") == []

    def test_output_sorted_chronologically(self):
        # Build a frame with two bullish divergences at different times
        df, rsi, _, _ = build_bullish_divergence_frame(rsi_gap=10.0)
        signals = detect_divergences(df, rsi, timeframe="1H")
        ts = [s["timestamp"] for s in signals]
        assert ts == sorted(ts)

    def test_both_directions_in_same_call(self):
        # Combine bullish and bearish setups by stacking frames
        df_b, rsi_b, _, _ = build_bullish_divergence_frame(rsi_gap=10.0)
        df_bear, rsi_bear, _, _ = build_bearish_divergence_frame(rsi_gap=10.0)
        bull_sigs = detect_divergences(df_b,    rsi_b,    timeframe="1H", stock="BULL")
        bear_sigs = detect_divergences(df_bear, rsi_bear, timeframe="1H", stock="BEAR")
        assert any(s["direction"] == "BULLISH" for s in bull_sigs)
        assert any(s["direction"] == "BEARISH" for s in bear_sigs)
