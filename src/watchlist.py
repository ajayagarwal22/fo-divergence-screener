"""
Pre-market watchlist scanner. Runs at 09:00 IST.

For each ticker in the universe, fetches 1D and 1H (resampled to 4H) data,
checks swing structure on both timeframes, and classifies the stock as
BULLISH, BEARISH, both, or RANGING.

Bullish: HH + HL on BOTH 1D and 4H.
Bearish: LL + LH on BOTH 1D and 4H.
Ranging: neither — excluded from all intraday scanning for the day.

A stock can appear on both lists (ambiguous / transitioning structure).
"""

import logging
from datetime import datetime, timedelta
from typing import Sequence

import pandas as pd
import pytz
import yfinance as yf

from config import MIN_ROWS_DAILY, MIN_ROWS_INTRADAY
from src.rsi import validate_dataframe
from src.swing import detect_swing_highs, detect_swing_lows

logger = logging.getLogger(__name__)

IST = pytz.timezone("Asia/Kolkata")


# ---------------------------------------------------------------------------
# Timezone normalisation
# ---------------------------------------------------------------------------

def _to_ist(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """
    Normalise a DatetimeIndex to IST.
    Handles: tz-naive (daily), UTC (intraday), already-IST — never double-converts.
    """
    if index.tzinfo is None:
        # yfinance daily data is tz-naive; treat it as IST dates
        return index.tz_localize(IST, ambiguous="infer", nonexistent="shift_forward")
    tz_str = str(index.tzinfo)
    if "Kolkata" in tz_str or "Calcutta" in tz_str:
        return index  # already IST — do not convert again
    return index.tz_convert(IST)


# ---------------------------------------------------------------------------
# yfinance helpers
# ---------------------------------------------------------------------------

def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex columns emitted by yfinance ≥0.2 single-ticker downloads."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def fetch_daily(ticker: str) -> pd.DataFrame | None:
    """
    Fetch 1D OHLCV for ticker (1-year history → ≥120 calendar days).
    Returns None and logs on any failure; never raises.
    """
    try:
        df = yf.download(ticker, period="1y", interval="1d",
                         progress=False, auto_adjust=True)
        df = _flatten_columns(df)
        if df.empty:
            logger.warning("%s: empty daily DataFrame from yfinance", ticker)
            return None
        df.index = _to_ist(df.index)
        if not validate_dataframe(df, timeframe="daily"):
            logger.warning("%s: daily data failed validation — skipping", ticker)
            return None
        return df
    except Exception as exc:
        logger.warning("%s: daily fetch error — %s", ticker, exc)
        return None


def fetch_1h(ticker: str) -> pd.DataFrame | None:
    """
    Fetch 1H OHLCV for the last 65 calendar days (requirement: ≥60 days).
    Returns None and logs on any failure; never raises.
    """
    end = datetime.now(tz=IST)
    start = end - timedelta(days=65)
    try:
        df = yf.download(
            ticker,
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            interval="1h",
            progress=False,
            auto_adjust=True,
        )
        df = _flatten_columns(df)
        if df.empty:
            logger.warning("%s: empty 1H DataFrame from yfinance", ticker)
            return None
        df.index = _to_ist(df.index)
        if not validate_dataframe(df, timeframe="intraday"):
            logger.warning("%s: 1H data failed validation — skipping", ticker)
            return None
        return df
    except Exception as exc:
        logger.warning("%s: 1H fetch error — %s", ticker, exc)
        return None


# ---------------------------------------------------------------------------
# OHLCV resampling
# ---------------------------------------------------------------------------

def resample_ohlcv(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """
    Resample OHLCV to any higher timeframe, keeping each trading day isolated.

    groupby(date) ensures the resampler never merges the last candle of one
    day with the first candle of the next — which would create phantom
    overnight candles with incorrect OHLCV values.

    freq examples: "1h" (15-min → 1H), "4h" (1H → 4H)
    """
    if df.empty or not isinstance(df.index, pd.DatetimeIndex):
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    frames = []
    for _date, group in df.groupby(df.index.date):
        if len(group) < 2:
            continue
        resampled = group.resample(freq).agg({
            "Open":   "first",
            "High":   "max",
            "Low":    "min",
            "Close":  "last",
            "Volume": "sum",
        }).dropna(subset=["Open", "Close"])
        if not resampled.empty:
            frames.append(resampled)

    if not frames:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    return pd.concat(frames).sort_index()


def resample_1h_to_4h(df_1h: pd.DataFrame) -> pd.DataFrame:
    """Backward-compat alias — prefer resample_ohlcv(df, '4h')."""
    return resample_ohlcv(df_1h, "4h")


# ---------------------------------------------------------------------------
# Trend structure helpers
# ---------------------------------------------------------------------------

def _swing_values(df: pd.DataFrame, high: bool) -> list[float]:
    """
    Extract chronologically ordered confirmed swing high or low price values.
    """
    if high:
        swings = detect_swing_highs(df["High"], confirmed=True)
        prices = df["High"]
    else:
        swings = detect_swing_lows(df["Low"], confirmed=True)
        prices = df["Low"]
    idx = swings.index[swings["swing"]]
    return [float(prices.loc[i]) for i in idx]


def _has_hh_hl(highs: list[float], lows: list[float]) -> bool:
    """
    True if the swing sequence contains at least one consecutive Higher High
    pair AND at least one consecutive Higher Low pair.
    """
    if len(highs) < 2 or len(lows) < 2:
        return False
    hh = any(highs[i] > highs[i - 1] for i in range(1, len(highs)))
    hl = any(lows[i]  > lows[i - 1]  for i in range(1, len(lows)))
    return hh and hl


def _has_ll_lh(highs: list[float], lows: list[float]) -> bool:
    """
    True if the swing sequence contains at least one consecutive Lower Low
    pair AND at least one consecutive Lower High pair.
    """
    if len(highs) < 2 or len(lows) < 2:
        return False
    ll = any(lows[i]  < lows[i - 1]  for i in range(1, len(lows)))
    lh = any(highs[i] < highs[i - 1] for i in range(1, len(highs)))
    return ll and lh


def classify_trend(df: pd.DataFrame) -> tuple[bool, bool]:
    """
    Classify the swing structure of a DataFrame.

    Returns (is_bullish, is_bearish).
    Both False  → RANGING.
    Both True   → ambiguous / transitioning; can appear on both lists.
    """
    highs = _swing_values(df, high=True)
    lows  = _swing_values(df, high=False)
    return _has_hh_hl(highs, lows), _has_ll_lh(highs, lows)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def scan_watchlist(
    universe: Sequence[str],
) -> tuple[list[str], list[str]]:
    """
    Pre-market watchlist scan over the given ticker universe.

    A stock is BULLISH  iff HH+HL on both 1D and 4H.
    A stock is BEARISH  iff LL+LH on both 1D and 4H.
    A stock is RANGING  if neither condition holds on either timeframe.

    Skips stocks with insufficient or invalid data; logs each skip reason.

    Returns
    -------
    (bullish_watchlist, bearish_watchlist) — lists of ticker strings.
    """
    bullish_watchlist: list[str] = []
    bearish_watchlist: list[str] = []

    for ticker in universe:
        logger.info("Scanning %s …", ticker)

        df_daily = fetch_daily(ticker)
        if df_daily is None:
            continue
        bull_1d, bear_1d = classify_trend(df_daily)

        # Skip 1H fetch early when stock is already ranging on daily
        if not bull_1d and not bear_1d:
            logger.info("%s: RANGING on 1D — skipping", ticker)
            continue

        df_1h = fetch_1h(ticker)
        if df_1h is None:
            continue
        df_4h = resample_1h_to_4h(df_1h)
        if len(df_4h) < 10:
            logger.warning("%s: 4H frame too short after resampling (%d rows) — skipping",
                           ticker, len(df_4h))
            continue

        bull_4h, bear_4h = classify_trend(df_4h)

        is_bullish = bull_1d and bull_4h
        is_bearish = bear_1d and bear_4h

        if is_bullish:
            bullish_watchlist.append(ticker)
        if is_bearish:
            bearish_watchlist.append(ticker)

        label = "/".join(filter(None, [
            "BULLISH" if is_bullish else "",
            "BEARISH" if is_bearish else "",
        ])) or "RANGING"
        logger.info("%s: %s", ticker, label)

    logger.info(
        "Scan complete — BULLISH: %d  BEARISH: %d  (universe: %d)",
        len(bullish_watchlist), len(bearish_watchlist), len(universe),
    )
    return bullish_watchlist, bearish_watchlist
