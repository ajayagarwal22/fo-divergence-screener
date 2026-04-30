"""
Level 2 alert engine — entry trigger monitoring.

After a Level 1 alert fires, this engine watches the 5-min chart for an
entry trigger. It checks four conditions on each successive 5-min candle
close. The first candle that satisfies all four conditions fires the
Level 2 alert. If no candle qualifies within LEVEL2_EXPIRY_CANDLES, the
Level 1 alert expires.

Bullish entry (all four must be true on the same candle close):
  1. close > high of the immediately preceding 5-min candle
  2. RSI(9) on 5-min < 70
  3. volume > 20-period SMA of volume on 5-min
  4. close > VWAP

Bearish entry — exact mirror:
  1. close < low of the immediately preceding 5-min candle
  2. RSI(9) on 5-min > 30
  3. volume > 20-period SMA of volume on 5-min
  4. close < VWAP
"""

import logging
from datetime import datetime, timedelta

import pandas as pd
import pytz
import yfinance as yf

from config import LEVEL2_EXPIRY_CANDLES, RSI_PERIOD_5MIN, VOLUME_SMA_PERIOD
from src.rsi import calculate_rsi
from src.strike_selector import recommend_strike
from src.vwap import calculate_vwap
from src.watchlist import _flatten_columns, _to_ist

logger = logging.getLogger(__name__)

IST = pytz.timezone("Asia/Kolkata")

# Days of 5-min history to fetch (covers RSI warm-up + vol SMA warm-up)
_FETCH_DAYS_5MIN = 7


# ---------------------------------------------------------------------------
# Core condition check
# ---------------------------------------------------------------------------

def check_level2_conditions(
    idx: int,
    df: pd.DataFrame,
    rsi: pd.Series,
    vwap: pd.Series,
    vol_sma: pd.Series,
    direction: str,
) -> bool:
    """
    Return True if all four Level 2 entry conditions are met at integer
    position `idx` in df.

    idx must be >= 1 (needs a preceding candle for condition 1).
    """
    if idx < 1 or idx >= len(df):
        return False

    close    = float(df["Close"].iloc[idx])
    prev_high = float(df["High"].iloc[idx - 1])
    prev_low  = float(df["Low"].iloc[idx - 1])
    rsi_val   = rsi.iloc[idx]
    vol       = float(df["Volume"].iloc[idx])
    vol_avg   = vol_sma.iloc[idx]
    vwap_val  = vwap.iloc[idx]

    # Any NaN in derived inputs → skip candle silently
    if pd.isna(rsi_val) or pd.isna(vol_avg) or pd.isna(vwap_val):
        return False

    vol_ok = vol > float(vol_avg)

    rsi_f = float(rsi_val)
    if direction == "BULLISH":
        return (
            close > prev_high              # condition 1: close above prev candle's high
            and 35 < rsi_f < 70           # condition 2: momentum building, not overbought
            and vol_ok                     # condition 3
            and close > float(vwap_val)   # condition 4
        )
    else:  # BEARISH
        return (
            close < prev_low              # condition 1: close below prev candle's low
            and 30 < rsi_f < 65          # condition 2: weakening, not yet oversold
            and vol_ok                    # condition 3
            and close < float(vwap_val)  # condition 4
        )


# ---------------------------------------------------------------------------
# Payload builder
# ---------------------------------------------------------------------------

def _build_payload(
    alert: dict,
    trigger_ts: pd.Timestamp,
    df: pd.DataFrame,
    rsi: pd.Series,
    vwap: pd.Series,
    vol_sma: pd.Series,
    idx: int,
) -> dict:
    direction = alert["direction"]
    close     = round(float(df["Close"].iloc[idx]), 2)
    vol       = int(df["Volume"].iloc[idx])
    vol_avg   = round(float(vol_sma.iloc[idx]), 0)
    vwap_val  = round(float(vwap.iloc[idx]), 2)
    rsi_val   = round(float(rsi.iloc[idx]), 2)

    # Stop loss: trigger candle low for bullish, high for bearish
    stop_loss = round(float(df["Low"].iloc[idx]), 2) if direction == "BULLISH" \
                else round(float(df["High"].iloc[idx]), 2)

    strike = recommend_strike(close, alert["stock"], direction)

    return {
        "stock":                alert["stock"],
        "direction":            direction,
        "entry_close":          close,
        "stop_loss":            stop_loss,
        "option_type":          strike["option_type"],
        "atm_strike":           strike["atm_strike"],
        "itm_strike":           strike["itm_strike"],
        "expiry":               strike["expiry"],
        "volume":               vol,
        "volume_20sma":         vol_avg,
        "vwap":                 vwap_val,
        "vwap_status":          "ABOVE" if close > vwap_val else "BELOW",
        "rsi_5min":             rsi_val,
        "timestamp":            str(trigger_ts),
        "divergence_timeframe": alert["timeframe"],
        "level1_timestamp":     alert["timestamp"],
        "status":               "TRIGGERED",
    }


# ---------------------------------------------------------------------------
# Single-alert scanner
# ---------------------------------------------------------------------------

def scan_level2(
    alert: dict,
    df_5min: pd.DataFrame,
    vwap: pd.Series,
) -> dict | None:
    """
    Scan the 5-min chart for a Level 2 entry trigger after a Level 1 alert.

    Parameters
    ----------
    alert    : Level 1 payload dict (must have 'direction' and 'timestamp')
    df_5min  : 5-min OHLCV DataFrame for the full trading day, IST-indexed.
               Must have enough prior history for RSI(9) and vol-SMA(20)
               warm-up.
    vwap     : VWAP Series aligned to df_5min.index (from calculate_vwap).

    Returns
    -------
    Level 2 payload dict if triggered within LEVEL2_EXPIRY_CANDLES, else None.
    """
    if df_5min.empty:
        return None

    rsi     = calculate_rsi(df_5min["Close"], RSI_PERIOD_5MIN)
    vol_sma = df_5min["Volume"].rolling(VOLUME_SMA_PERIOD).mean()

    direction = alert["direction"]

    # Locate candles strictly after the Level 1 timestamp
    l1_ts = pd.Timestamp(alert["timestamp"])
    if l1_ts.tzinfo is None:
        l1_ts = l1_ts.tz_localize(IST)

    post_mask = df_5min.index > l1_ts
    post_df   = df_5min[post_mask]

    if post_df.empty:
        logger.debug("%s: no 5-min candles after Level 1 at %s", alert["stock"], l1_ts)
        return None

    for i, ts in enumerate(post_df.index):
        if i >= LEVEL2_EXPIRY_CANDLES:
            logger.debug("%s: Level 2 expired after %d candles", alert["stock"], LEVEL2_EXPIRY_CANDLES)
            return None

        idx = int(df_5min.index.searchsorted(ts))
        if check_level2_conditions(idx, df_5min, rsi, vwap, vol_sma, direction):
            logger.info(
                "Level 2 trigger: %s %s at %s (entry %.2f)",
                direction, alert["stock"], ts, df_5min["Close"].iloc[idx],
            )
            return _build_payload(alert, ts, df_5min, rsi, vwap, vol_sma, idx)

    return None


# ---------------------------------------------------------------------------
# Phase 1 data helper
# ---------------------------------------------------------------------------

def fetch_5min(ticker: str, lookback_days: int = _FETCH_DAYS_5MIN) -> pd.DataFrame | None:
    """
    Fetch 5-min OHLCV for the last `lookback_days` calendar days.
    Returns None and logs on any failure.
    """
    end   = datetime.now(tz=IST)
    start = end - timedelta(days=lookback_days)
    try:
        df = yf.download(
            ticker,
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            interval="5m",
            progress=False,
            auto_adjust=False,
        )
        df = _flatten_columns(df)
        if "Adj Close" in df.columns:
            df = df.drop(columns=["Adj Close"])
        if df.empty:
            logger.warning("%s: empty 5-min DataFrame from yfinance", ticker)
            return None
        df.index = _to_ist(df.index)
        return df
    except Exception as exc:
        logger.warning("%s: 5-min fetch error — %s", ticker, exc)
        return None


def scan_level2_historical(
    alerts: list[dict],
    scan_date: str | None = None,
) -> list[dict]:
    """
    Phase 1 helper: for every active Level 1 alert, fetch 5-min data,
    compute VWAP for scan_date, and check Level 2 conditions.

    Returns a list of Level 2 payload dicts for all triggered alerts.
    scan_date: "YYYY-MM-DD" — defaults to today.
    """
    if not alerts:
        return []

    target_date = (
        pd.Timestamp(scan_date).date()
        if scan_date
        else datetime.now(tz=IST).date()
    )
    triggered: list[dict] = []

    # Group alerts by ticker to minimise fetches
    by_ticker: dict[str, list[dict]] = {}
    for a in alerts:
        by_ticker.setdefault(a["stock"], []).append(a)

    for ticker, ticker_alerts in by_ticker.items():
        df_all = fetch_5min(ticker)
        if df_all is None:
            continue

        # Slice to just the scan date for VWAP (must never cross day boundary)
        day_mask = df_all.index.date == target_date
        df_day   = df_all[day_mask].copy()
        if df_day.empty:
            logger.warning("%s: no 5-min candles for %s", ticker, target_date)
            continue

        vwap = calculate_vwap(df_day)

        for alert in ticker_alerts:
            if alert.get("status") != "ACTIVE":
                continue
            result = scan_level2(alert, df_day, vwap)
            if result:
                triggered.append(result)

    return triggered
