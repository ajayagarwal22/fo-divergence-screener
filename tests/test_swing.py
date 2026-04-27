"""
Unit tests for swing point detection using synthetic data with known answers.

Each test constructs a price series where the correct swing points are
obvious by inspection, then asserts exactly those indices are flagged.
"""

import sys
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, ".")
from src.swing import detect_swing_highs, detect_swing_lows


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_series(values: list[float]) -> pd.Series:
    return pd.Series(values, dtype=float)


def swing_indices(result: pd.DataFrame) -> list[int]:
    """Return integer positions where swing=True."""
    return list(result.index[result["swing"]].tolist())


# ---------------------------------------------------------------------------
# Swing HIGH — confirmed=True
# ---------------------------------------------------------------------------

class TestSwingHighConfirmed:
    def test_single_clear_peak(self):
        # Index 3 is the only peak: 3 lower values on each side
        vals = [1, 2, 3, 10, 3, 2, 1]
        result = detect_swing_highs(make_series(vals), confirmed=True)
        assert swing_indices(result) == [3]

    def test_no_swing_when_neighbour_equal(self):
        # strict >: tied value on the right disqualifies
        vals = [1, 2, 3, 10, 10, 2, 1]
        result = detect_swing_highs(make_series(vals), confirmed=True)
        assert swing_indices(result) == []

    def test_two_separate_peaks(self):
        # Peaks at index 3 and index 10 — enough separation for 3-candle windows
        #        0  1  2   3  4  5   6   7   8   9  10  11  12  13
        vals = [1, 2, 3, 10, 3, 2,  1,  2,  3, 4, 20,  4,  3,  2]
        result = detect_swing_highs(make_series(vals), confirmed=True)
        assert swing_indices(result) == [3, 10]

    def test_peak_too_close_to_start(self):
        # Index 1 could be a peak but only has 1 candle to its left — not enough
        vals = [1, 10, 3, 2, 1, 2, 3]
        result = detect_swing_highs(make_series(vals), confirmed=True)
        assert swing_indices(result) == []

    def test_peak_too_close_to_end(self):
        # Index 5 could be a peak but only has 1 candle to its right
        vals = [1, 2, 3, 2, 1, 10, 3]
        result = detect_swing_highs(make_series(vals), confirmed=True)
        assert swing_indices(result) == []

    def test_provisional_flag_is_false(self):
        vals = [1, 2, 3, 10, 3, 2, 1]
        result = detect_swing_highs(make_series(vals), confirmed=True)
        # All provisional flags must be False in confirmed mode
        assert not result["provisional"].any()

    def test_flat_series_no_swings(self):
        vals = [5.0] * 10
        result = detect_swing_highs(make_series(vals), confirmed=True)
        assert swing_indices(result) == []

    def test_monotonic_ascending_no_swings(self):
        vals = list(range(10))
        result = detect_swing_highs(make_series(vals), confirmed=True)
        assert swing_indices(result) == []

    def test_output_index_matches_input(self):
        idx = pd.date_range("2024-01-01", periods=7, freq="D")
        vals = [1, 2, 3, 10, 3, 2, 1]
        result = detect_swing_highs(pd.Series(vals, index=idx), confirmed=True)
        # swing should be at the 4th element (index[3])
        assert result["swing"].sum() == 1
        assert result.loc[idx[3], "swing"] is True or result.loc[idx[3], "swing"] == True


# ---------------------------------------------------------------------------
# Swing HIGH — confirmed=False (provisional / live mode)
# ---------------------------------------------------------------------------

class TestSwingHighProvisional:
    def test_provisional_flag_set(self):
        vals = [1, 2, 3, 10, 3, 2, 1]
        result = detect_swing_highs(make_series(vals), confirmed=False)
        # Index 3: 3 lower values to its left → provisional swing
        assert result.loc[3, "swing"] is True or result.loc[3, "swing"] == True
        assert result.loc[3, "provisional"] is True or result.loc[3, "provisional"] == True

    def test_right_side_not_required(self):
        # Index 3 has 3 lower values to the left; right side is ascending (not lower)
        # With confirmed=False this should still be flagged
        vals = [1, 2, 3, 10, 11, 12, 13]
        result = detect_swing_highs(make_series(vals), confirmed=False)
        assert result.loc[3, "swing"] is True or result.loc[3, "swing"] == True

    def test_confirmed_would_miss_but_provisional_catches(self):
        # Peak at index 3 — right side immediately rises again (index 4 > index 3)
        # confirmed=True: NOT a swing high (right side not lower)
        # confirmed=False: IS a swing high (left side qualifies)
        vals = [1, 2, 3, 10, 12, 8, 5]
        confirmed_result = detect_swing_highs(make_series(vals), confirmed=True)
        provisional_result = detect_swing_highs(make_series(vals), confirmed=False)
        assert 3 not in swing_indices(confirmed_result)
        assert 3 in swing_indices(provisional_result)

    def test_all_swing_flags_are_provisional(self):
        vals = [1, 2, 3, 10, 3, 2, 3, 10, 3, 2, 1]
        result = detect_swing_highs(make_series(vals), confirmed=False)
        swings = result[result["swing"]]
        assert swings["provisional"].all()


# ---------------------------------------------------------------------------
# Swing LOW — confirmed=True
# ---------------------------------------------------------------------------

class TestSwingLowConfirmed:
    def test_single_clear_trough(self):
        vals = [10, 8, 6, 1, 6, 8, 10]
        result = detect_swing_lows(make_series(vals), confirmed=True)
        assert swing_indices(result) == [3]

    def test_no_swing_when_neighbour_equal(self):
        # tied value on the left disqualifies (strict <)
        vals = [10, 8, 1, 1, 6, 8, 10]
        result = detect_swing_lows(make_series(vals), confirmed=True)
        assert swing_indices(result) == []

    def test_two_separate_troughs(self):
        #        0   1   2   3   4   5   6   7   8   9  10  11  12  13
        vals = [10, 8, 6,  1,  6,  8, 10,  8,  6,  4,  0,  4,  6,  8]
        result = detect_swing_lows(make_series(vals), confirmed=True)
        assert swing_indices(result) == [3, 10]

    def test_trough_too_close_to_end(self):
        vals = [10, 8, 6, 4, 6, 8, 1]
        result = detect_swing_lows(make_series(vals), confirmed=True)
        assert swing_indices(result) == []

    def test_provisional_flag_is_false(self):
        vals = [10, 8, 6, 1, 6, 8, 10]
        result = detect_swing_lows(make_series(vals), confirmed=True)
        assert not result["provisional"].any()


# ---------------------------------------------------------------------------
# Swing LOW — confirmed=False (provisional / live mode)
# ---------------------------------------------------------------------------

class TestSwingLowProvisional:
    def test_provisional_flag_set(self):
        vals = [10, 8, 6, 1, 6, 8, 10]
        result = detect_swing_lows(make_series(vals), confirmed=False)
        assert result.loc[3, "swing"] is True or result.loc[3, "swing"] == True
        assert result.loc[3, "provisional"] is True or result.loc[3, "provisional"] == True

    def test_confirmed_misses_provisional_catches(self):
        # Trough at index 3 — right side falls further immediately
        vals = [10, 8, 6, 1, 0, 4, 8]
        confirmed_result = detect_swing_lows(make_series(vals), confirmed=True)
        provisional_result = detect_swing_lows(make_series(vals), confirmed=False)
        assert 3 not in swing_indices(confirmed_result)
        assert 3 in swing_indices(provisional_result)


# ---------------------------------------------------------------------------
# Custom lookback
# ---------------------------------------------------------------------------

class TestCustomLookback:
    def test_lookback_1_swing_high(self):
        # With lookback=1, index 1 (value 5) is a swing high: 5 > 1 and 5 > 3
        vals = [1, 5, 3]
        result = detect_swing_highs(make_series(vals), confirmed=True, lookback=1)
        assert swing_indices(result) == [1]

    def test_lookback_2_swing_high_not_lookback_1(self):
        # Index 2 (value 10): left=[3,1], right=[3,1] — swing with lookback=2
        # Index 1 (value 3): left=[1], right=[10] — NOT a swing (right side higher)
        vals = [1, 3, 10, 3, 1]
        result_lb2 = detect_swing_highs(make_series(vals), confirmed=True, lookback=2)
        assert swing_indices(result_lb2) == [2]

    def test_lookback_5_requires_5_candles_each_side(self):
        # Peak at index 5, 5 lower values on each side
        vals = [1, 2, 3, 4, 5, 20, 5, 4, 3, 2, 1]
        result = detect_swing_highs(make_series(vals), confirmed=True, lookback=5)
        assert swing_indices(result) == [5]


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_series_shorter_than_two_lookbacks_returns_no_swings(self):
        # With lookback=3, need at least 7 candles for one confirmed swing
        vals = [1, 5, 1]  # only 3 candles
        result = detect_swing_highs(make_series(vals), confirmed=True)
        assert swing_indices(result) == []

    def test_nan_values_do_not_crash(self):
        vals = [1.0, 2.0, float("nan"), 10.0, 3.0, 2.0, 1.0]
        # Should not raise — NaN comparisons return False, so NaN is never a swing
        result = detect_swing_highs(make_series(vals), confirmed=True)
        assert isinstance(result, pd.DataFrame)

    def test_single_element_series(self):
        result = detect_swing_highs(make_series([42.0]), confirmed=True)
        assert swing_indices(result) == []

    def test_output_shape_matches_input(self):
        vals = [1, 2, 3, 10, 3, 2, 1]
        s = make_series(vals)
        result = detect_swing_highs(s, confirmed=True)
        assert len(result) == len(s)
        assert list(result.columns) == ["swing", "provisional"]
