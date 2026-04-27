"""
VWAP — Volume Weighted Average Price.

Standard anchored VWAP that resets at 09:15 IST on each trading day.
Cumulation starts from the first candle at or after 09:15; candles before
that time (if any exist in the DataFrame) receive NaN.

Formula: VWAP = cumsum(volume × typical_price) / cumsum(volume)
         typical_price = (High + Low + Close) / 3
"""

import logging

import pandas as pd
import pytz

logger = logging.getLogger(__name__)

IST = pytz.timezone("Asia/Kolkata")
_MARKET_OPEN_TIME = "09:15"


def calculate_vwap(df: pd.DataFrame) -> pd.Series:
    """
    Calculate VWAP for a single trading day's 5-min OHLCV DataFrame.

    Parameters
    ----------
    df : 5-min OHLCV DataFrame with an IST-aware DatetimeIndex.
         Expected columns: High, Low, Close, Volume.
         Should contain data for a single trading day; multi-day input
         is accepted but cumulation is not reset between days — call
         this function once per day with that day's slice.

    Returns
    -------
    pd.Series of VWAP values aligned to df.index.
    Candles before 09:15 receive NaN.
    NaN where cumulative volume is zero (e.g. zero-volume candles at open).
    """
    required = {"High", "Low", "Close", "Volume"}
    missing = required - set(df.columns)
    if missing:
        logger.warning("calculate_vwap: missing columns %s", missing)
        return pd.Series(float("nan"), index=df.index)

    if df.empty:
        return pd.Series(dtype=float)

    # Anchor to 09:15 — candles before market open are excluded from cumulation
    open_time = pd.Timestamp(_MARKET_OPEN_TIME).time()

    # Handle both tz-aware and tz-naive indices gracefully
    try:
        times = df.index.time
    except AttributeError:
        logger.warning("calculate_vwap: index has no .time — is it a DatetimeIndex?")
        return pd.Series(float("nan"), index=df.index)

    trading_mask = times >= open_time
    df_trading = df.loc[trading_mask]

    if df_trading.empty:
        logger.warning("calculate_vwap: no candles at or after %s", _MARKET_OPEN_TIME)
        return pd.Series(float("nan"), index=df.index)

    tp  = (df_trading["High"] + df_trading["Low"] + df_trading["Close"]) / 3
    # yfinance returns Volume=0 for the 09:15 opening candle on NSE — the
    # auction trades are not included.  Treat NaN volume as 0 so those
    # candles don't contribute to the cumulation; 0*NaN = NaN in IEEE 754
    # so also fill the tpvol product before cumulating.
    vol   = df_trading["Volume"].fillna(0)
    tpvol = (tp * vol).fillna(0)

    cum_vol   = vol.cumsum()
    cum_tpvol = tpvol.cumsum()

    # VWAP is undefined until the first candle with non-zero cumulative volume.
    # .where() leaves valid values in place and sets the rest to NaN cleanly.
    vwap = cum_tpvol / cum_vol.where(cum_vol > 0)

    # Re-align to the full input index; pre-09:15 and zero-volume positions → NaN
    return vwap.reindex(df.index)
