"""
RSI calculation using Wilder's smoothing (RMA).
Matches TradingView's RSI implementation.
"""

import logging
import pandas as pd

from config import MIN_ROWS_INTRADAY, MIN_ROWS_DAILY, MAX_NAN_PCT

logger = logging.getLogger(__name__)


def validate_dataframe(df: pd.DataFrame, timeframe: str = "intraday") -> bool:
    """
    Validate a OHLCV DataFrame before any calculation.
    Returns True if valid, False (and logs reason) if not.
    """
    min_rows = MIN_ROWS_DAILY if timeframe == "daily" else MIN_ROWS_INTRADAY

    if len(df) < min_rows:
        logger.warning(
            "Insufficient rows: got %d, need %d for %s", len(df), min_rows, timeframe
        )
        return False

    ohlcv_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    nan_pct = df[ohlcv_cols].isna().mean().max()
    if nan_pct > MAX_NAN_PCT:
        logger.warning("NaN percentage %.1f%% exceeds 5%% threshold", nan_pct * 100)
        return False

    if not df.index.is_monotonic_increasing:
        logger.warning("Timestamps are not monotonically increasing")
        return False

    if df.index.duplicated().any():
        logger.warning("Duplicate timestamps detected")
        return False

    return True


def calculate_rsi(close: pd.Series, period: int) -> pd.Series:
    """
    Wilder's RSI (RMA). Identical to TradingView's default RSI.

    Uses EWM with alpha=1/period and adjust=False, which is the
    mathematical equivalent of Wilder's smoothing / Running Moving Average.
    """
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def get_rsi(df: pd.DataFrame, period: int, timeframe: str = "intraday") -> pd.Series | None:
    """
    Validate df, then return RSI Series aligned to df.index.
    Returns None if validation fails.
    """
    if not validate_dataframe(df, timeframe):
        return None
    return calculate_rsi(df["Close"], period)
