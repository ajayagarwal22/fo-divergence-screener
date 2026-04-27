"""
Swing point detection.

A swing high at index i: high[i] is strictly greater than every candle
within SWING_LOOKBACK_CANDLES on each side (confirmed=True) or just the
left side (confirmed=False).

A swing low at index i: low[i] is strictly less than every candle within
SWING_LOOKBACK_CANDLES on each side (confirmed=True) or just the left side.

Returns a DataFrame with columns:
    swing       bool  — True where a swing point exists
    provisional bool  — True when confirmed=False (live mode), False otherwise
"""

import numpy as np
import pandas as pd

from config import SWING_LOOKBACK_CANDLES


def _detect_swings(
    series: pd.Series,
    high: bool,
    confirmed: bool,
    lookback: int,
) -> pd.DataFrame:
    """
    Core detection loop shared by swing highs and swing lows.

    high=True  → find swing highs (strictly greater than neighbours)
    high=False → find swing lows  (strictly less than neighbours)
    """
    vals = series.to_numpy(dtype=float)
    n = len(vals)
    is_swing = np.zeros(n, dtype=bool)

    # Earliest index that can possibly be a swing
    start = lookback
    # Latest index that can possibly be a confirmed swing
    end = n - lookback if confirmed else n

    for i in range(start, end):
        v = vals[i]

        # Left-side check (always required)
        left = vals[i - lookback : i]  # lookback values immediately to the left
        if high:
            if not np.all(v > left):
                continue
        else:
            if not np.all(v < left):
                continue

        # Right-side check (confirmed mode only)
        if confirmed:
            right = vals[i + 1 : i + lookback + 1]
            if high:
                if not np.all(v > right):
                    continue
            else:
                if not np.all(v < right):
                    continue

        is_swing[i] = True

    swing_series = pd.Series(is_swing, index=series.index)
    provisional_series = pd.Series(
        is_swing & (not confirmed), index=series.index
    )
    return pd.DataFrame({"swing": swing_series, "provisional": provisional_series})


def detect_swing_highs(
    highs: pd.Series,
    confirmed: bool = True,
    lookback: int = SWING_LOOKBACK_CANDLES,
) -> pd.DataFrame:
    """
    Detect swing highs in a Series of high prices.

    confirmed=True  — requires lookback candles on BOTH sides (backtesting).
    confirmed=False — requires lookback candles on LEFT side only; all results
                      are marked provisional=True (live trading).
    """
    return _detect_swings(highs, high=True, confirmed=confirmed, lookback=lookback)


def detect_swing_lows(
    lows: pd.Series,
    confirmed: bool = True,
    lookback: int = SWING_LOOKBACK_CANDLES,
) -> pd.DataFrame:
    """
    Detect swing lows in a Series of low prices.

    confirmed=True  — requires lookback candles on BOTH sides (backtesting).
    confirmed=False — requires lookback candles on LEFT side only; all results
                      are marked provisional=True (live trading).
    """
    return _detect_swings(lows, high=False, confirmed=confirmed, lookback=lookback)
