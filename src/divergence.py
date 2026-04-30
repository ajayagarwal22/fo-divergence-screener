"""
Divergence detection — Level 1 alert payload generation.

Scans an OHLCV DataFrame + RSI Series for bullish and bearish divergences.

Bullish divergence: price makes a lower low while RSI makes a higher low
  at the same two pivot points, with qualifying RSI gap and declining volume.

Bearish divergence: price makes a higher high while RSI makes a lower high
  at the same two pivot points, with qualifying RSI gap and declining volume.

Returns a list of Level 1 payload dicts ready for the alert engine.
"""

import logging
import pandas as pd

from config import (
    DIVERGENCE_LOOKBACK_CANDLES,
    RSI_GAP_MIN_15MIN,
    RSI_GAP_MIN_1H,
    SWING_LOOKBACK_CANDLES,
)
from src.swing import detect_swing_highs, detect_swing_lows
from src.volume import volume_declining

logger = logging.getLogger(__name__)

# Maps timeframe label to RSI gap threshold
_RSI_GAP = {
    "15min": RSI_GAP_MIN_15MIN,
    "1H": RSI_GAP_MIN_1H,
}


def _fmt_ts(ts) -> str:
    try:
        return ts.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return str(ts)


def _scan_bullish(
    df: pd.DataFrame,
    rsi: pd.Series,
    gap_min: float,
    stock: str,
    timeframe: str,
    confirmed: bool,
) -> list[dict]:
    """
    Find all candles that are confirmed swing lows and form a bullish
    divergence with a prior swing low within DIVERGENCE_LOOKBACK_CANDLES.
    Returns one signal per qualifying current pivot (most-recent prior pivot wins).
    """
    swing_df = detect_swing_lows(df["Low"], confirmed=confirmed)
    lows = df["Low"]
    vols = df["Volume"]
    n = len(df)
    signals = []

    for i in range(1, n):
        if not swing_df.iloc[i]["swing"]:
            continue

        rsi_i = rsi.iloc[i]
        if pd.isna(rsi_i):
            continue

        price_i = float(lows.iloc[i])
        window_start = max(0, i - DIVERGENCE_LOOKBACK_CANDLES)

        # Search backward from i-1 — most recent prior pivot gets priority
        for j in range(i - 1, window_start - 1, -1):
            if not swing_df.iloc[j]["swing"]:
                continue

            rsi_j = rsi.iloc[j]
            if pd.isna(rsi_j):
                continue

            price_j = float(lows.iloc[j])

            # Condition 1: price lower low
            if price_i >= price_j:
                continue

            # Condition 2: RSI higher low
            if rsi_i <= rsi_j:
                continue

            # Condition 3: RSI gap
            rsi_gap = float(rsi_i - rsi_j)
            if rsi_gap < gap_min:
                continue

            # Condition 4: first RSI low must be below midline — divergence must
            # originate from weakening/oversold territory, not bullish oscillation
            if float(rsi_j) >= 50:
                continue

            vol_declining = volume_declining(j, i, vols)

            signals.append({
                "stock": stock,
                "direction": "BULLISH",
                "timeframe": timeframe,
                "rsi_low_1": round(float(rsi_j), 2),
                "rsi_low_2": round(float(rsi_i), 2),
                "rsi_gap": round(rsi_gap, 2),
                "volume_declining": vol_declining,
                "price_low_1": round(price_j, 2),
                "price_low_2": round(price_i, 2),
                "timestamp": _fmt_ts(df.index[i]),
                "expiry_candle_count": 0,
                "status": "ACTIVE",
            })
            break  # most-recent prior pivot only

    return signals


def _scan_bearish(
    df: pd.DataFrame,
    rsi: pd.Series,
    gap_min: float,
    stock: str,
    timeframe: str,
    confirmed: bool,
) -> list[dict]:
    """
    Find all candles that are confirmed swing highs and form a bearish
    divergence with a prior swing high within DIVERGENCE_LOOKBACK_CANDLES.
    Returns one signal per qualifying current pivot (most-recent prior pivot wins).
    """
    swing_df = detect_swing_highs(df["High"], confirmed=confirmed)
    highs = df["High"]
    vols = df["Volume"]
    n = len(df)
    signals = []

    for i in range(1, n):
        if not swing_df.iloc[i]["swing"]:
            continue

        rsi_i = rsi.iloc[i]
        if pd.isna(rsi_i):
            continue

        price_i = float(highs.iloc[i])
        window_start = max(0, i - DIVERGENCE_LOOKBACK_CANDLES)

        # Search backward — most recent prior pivot gets priority
        for j in range(i - 1, window_start - 1, -1):
            if not swing_df.iloc[j]["swing"]:
                continue

            rsi_j = rsi.iloc[j]
            if pd.isna(rsi_j):
                continue

            price_j = float(highs.iloc[j])

            # Condition 1: price higher high
            if price_i <= price_j:
                continue

            # Condition 2: RSI lower high
            if rsi_i >= rsi_j:
                continue

            # Condition 3: RSI gap
            rsi_gap = float(rsi_j - rsi_i)
            if rsi_gap < gap_min:
                continue

            # Condition 4: first RSI high must be above midline — divergence must
            # originate from overbought/strengthening territory, not bearish oscillation
            if float(rsi_j) <= 50:
                continue

            vol_declining = volume_declining(j, i, vols)

            signals.append({
                "stock": stock,
                "direction": "BEARISH",
                "timeframe": timeframe,
                "rsi_low_1": round(float(rsi_j), 2),
                "rsi_low_2": round(float(rsi_i), 2),
                "rsi_gap": round(rsi_gap, 2),
                "volume_declining": vol_declining,
                "price_low_1": round(price_j, 2),
                "price_low_2": round(price_i, 2),
                "timestamp": _fmt_ts(df.index[i]),
                "expiry_candle_count": 0,
                "status": "ACTIVE",
            })
            break  # most-recent prior pivot only

    return signals


def detect_divergences(
    df: pd.DataFrame,
    rsi: pd.Series,
    timeframe: str,
    stock: str = "",
    confirmed: bool = True,
) -> list[dict]:
    """
    Scan df for bullish and bearish divergences and return Level 1 payloads.

    Parameters
    ----------
    df        : OHLCV DataFrame; must have columns Open, High, Low, Close, Volume
    rsi       : RSI Series aligned to df.index (from src.rsi.calculate_rsi)
    timeframe : "15min" or "1H" — determines RSI gap threshold
    stock     : ticker string written into each payload
    confirmed : passed to swing detection (True for backtesting, False for live)

    Returns
    -------
    List of Level 1 alert dicts, sorted chronologically by timestamp.
    Empty list if no divergences found or timeframe is unrecognised.
    """
    if timeframe not in _RSI_GAP:
        logger.warning("Unknown timeframe '%s' — must be one of %s", timeframe, list(_RSI_GAP))
        return []

    required_cols = {"High", "Low", "Close", "Volume"}
    missing = required_cols - set(df.columns)
    if missing:
        logger.warning("DataFrame missing columns: %s", missing)
        return []

    gap_min = _RSI_GAP[timeframe]

    bullish = _scan_bullish(df, rsi, gap_min, stock, timeframe, confirmed)
    bearish = _scan_bearish(df, rsi, gap_min, stock, timeframe, confirmed)

    all_signals = bullish + bearish
    all_signals.sort(key=lambda x: x["timestamp"])
    return all_signals
