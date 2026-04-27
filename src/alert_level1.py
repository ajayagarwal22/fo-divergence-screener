"""
Level 1 alert engine — divergence detection on watchlist stocks.

Runs 09:30–15:00 IST. On each scan cycle it:
  1. Checks PAUSE.flag — halts alert sending if present.
  2. Checks time is within the alert window.
  3. Skips expiry-day stocks before 10:00 IST.
  4. For each watchlist stock, runs divergence detection on 15-min and
     1H (resampled from 15-min within each trading day).
  5. Creates new Level 1 alert payloads for qualifying divergences.
  6. Persists the active alert list to state/alerts_YYYYMMDD.json after
     every new alert (crash recovery).

Phase 1 helper `fetch_and_scan()` pulls yfinance data and returns all
Level 1 alerts found for a stock on a given scan date.
"""

import json
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Sequence

import pandas as pd
import pytz
import yfinance as yf

from config import (
    ALERT_CUTOFF,
    ALERT_START,
    MIN_ROWS_INTRADAY,
    RSI_PERIOD_15MIN,
    RSI_PERIOD_1H,
)
from src.divergence import detect_divergences
from src.rsi import get_rsi, validate_dataframe
from src.watchlist import _flatten_columns, _to_ist, resample_ohlcv

logger = logging.getLogger(__name__)

IST = pytz.timezone("Asia/Kolkata")
_STATE_DIR = Path("state")
_PAUSE_FLAG = Path("PAUSE.flag")
_EXPIRY_CALENDAR = Path("expiry_calendar.txt")

# Minimum 15-min candle history to fetch (days).
# Covers: RSI(9) warm-up ~50 candles + divergence lookback 20 candles.
_FETCH_DAYS_15MIN = 15


# ---------------------------------------------------------------------------
# Kill switch
# ---------------------------------------------------------------------------

def check_kill_switch() -> bool:
    """Return True (and log) if PAUSE.flag exists in the project root."""
    if _PAUSE_FLAG.exists():
        logger.warning("PAUSE.flag detected — alert sending halted. Remove the file to resume.")
        return True
    return False


# ---------------------------------------------------------------------------
# Time-window helpers
# ---------------------------------------------------------------------------

def _parse_hhmm(hhmm: str) -> tuple[int, int]:
    h, m = hhmm.split(":")
    return int(h), int(m)


def is_in_alert_window(now: pd.Timestamp) -> bool:
    """Return True if now is within ALERT_START–ALERT_CUTOFF (inclusive/exclusive)."""
    t = now.time()
    start_h, start_m = _parse_hhmm(ALERT_START)
    cut_h,   cut_m   = _parse_hhmm(ALERT_CUTOFF)
    start = pd.Timestamp(now.date()).replace(hour=start_h, minute=start_m).time()
    cutoff = pd.Timestamp(now.date()).replace(hour=cut_h,  minute=cut_m).time()
    return start <= t < cutoff


# ---------------------------------------------------------------------------
# Expiry calendar
# ---------------------------------------------------------------------------

def load_expiry_calendar() -> dict[str, list[str]]:
    """
    Parse expiry_calendar.txt.
    Returns dict mapping "YYYY-MM-DD" → list of ticker strings (no .NS suffix).
    Lines starting with # are comments.
    """
    cal: dict[str, list[str]] = {}
    if not _EXPIRY_CALENDAR.exists():
        return cal
    for line in _EXPIRY_CALENDAR.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            continue
        date_part, tickers_part = line.split(":", 1)
        date_str = date_part.strip()
        tickers  = [t.strip().upper().replace(".NS", "") for t in tickers_part.split(",") if t.strip()]
        cal[date_str] = tickers
    return cal


def is_expiry_excluded(
    ticker: str,
    now: pd.Timestamp,
    calendar: dict[str, list[str]],
) -> bool:
    """
    Return True if ticker is on expiry today AND current time is before 10:00 IST.
    Ticker comparison is case-insensitive and ignores the .NS suffix.
    """
    date_str = now.strftime("%Y-%m-%d")
    expiry_stocks = calendar.get(date_str, [])
    if not expiry_stocks:
        return False
    clean = ticker.upper().replace(".NS", "")
    if clean not in expiry_stocks:
        return False
    ten_am = now.replace(hour=10, minute=0, second=0, microsecond=0).time()
    return now.time() < ten_am


# ---------------------------------------------------------------------------
# State persistence (crash recovery)
# ---------------------------------------------------------------------------

def _state_path(date_str: str) -> Path:
    _STATE_DIR.mkdir(exist_ok=True)
    return _STATE_DIR / f"alerts_{date_str}.json"


def load_state(date_str: str) -> list[dict]:
    """Load today's active alert list from disk. Returns [] if none exists."""
    path = _state_path(date_str)
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        logger.warning("Failed to load state from %s: %s", path, exc)
        return []


def save_state(alerts: list[dict], date_str: str) -> None:
    """Persist the full active alert list to state/alerts_YYYYMMDD.json."""
    path = _state_path(date_str)
    try:
        path.write_text(json.dumps(alerts, indent=2, default=str))
    except Exception as exc:
        logger.error("Failed to save state to %s: %s", path, exc)


def _alert_key(alert: dict) -> tuple:
    """Deduplication key: same stock/direction/timeframe/timestamp = same alert."""
    return (alert["stock"], alert["direction"], alert["timeframe"], alert["timestamp"])


# ---------------------------------------------------------------------------
# Data fetching (Phase 1 / yfinance)
# ---------------------------------------------------------------------------

def fetch_15min(ticker: str, lookback_days: int = _FETCH_DAYS_15MIN) -> pd.DataFrame | None:
    """
    Fetch 15-min OHLCV history for the last `lookback_days` calendar days.
    Returns None and logs on any failure.
    """
    end   = datetime.now(tz=IST)
    start = end - timedelta(days=lookback_days)
    try:
        df = yf.download(
            ticker,
            start=start.strftime("%Y-%m-%d"),
            end=end.strftime("%Y-%m-%d"),
            interval="15m",
            progress=False,
            auto_adjust=False,
        )
        df = _flatten_columns(df)
        if "Adj Close" in df.columns:
            df = df.drop(columns=["Adj Close"])
        if df.empty:
            logger.warning("%s: empty 15-min DataFrame from yfinance", ticker)
            return None
        df.index = _to_ist(df.index)
        if not validate_dataframe(df, timeframe="intraday"):
            logger.warning("%s: 15-min data failed validation", ticker)
            return None
        return df
    except Exception as exc:
        logger.warning("%s: 15-min fetch error — %s", ticker, exc)
        return None


# ---------------------------------------------------------------------------
# Core scan logic
# ---------------------------------------------------------------------------

def _scan_ticker(
    ticker: str,
    direction: str,
    df_15min: pd.DataFrame,
    now: pd.Timestamp,
    existing_keys: set[tuple],
    confirmed: bool = True,
) -> list[dict]:
    """
    Detect Level 1 divergences for one stock on 15-min and 1H timeframes.
    Returns only NEW alerts (not already in existing_keys).

    direction : "BULLISH", "BEARISH", or "BOTH"
    now       : scan-time cutoff — candles after this timestamp are excluded.
    confirmed : True for backtesting (strict 6-candle swing); False for live
                (left-side only, 3-candle) to avoid 45-min signal delay.
    """
    # Clip data to candles strictly up to and including `now`
    df = df_15min[df_15min.index <= now].copy()
    if len(df) < MIN_ROWS_INTRADAY:
        logger.debug("%s: insufficient 15-min rows (%d)", ticker, len(df))
        return []

    new_alerts: list[dict] = []

    # ---- 15-min divergence ----
    rsi_15 = get_rsi(df, RSI_PERIOD_15MIN, timeframe="intraday")
    if rsi_15 is not None:
        for signal in detect_divergences(df, rsi_15, timeframe="15min", stock=ticker,
                                         confirmed=confirmed):
            if _should_include(signal, direction, now, existing_keys):
                new_alerts.append(signal)
                existing_keys.add(_alert_key(signal))

    # ---- 1H divergence (resampled from 15-min) ----
    df_1h = resample_ohlcv(df, "1h")
    if len(df_1h) >= MIN_ROWS_INTRADAY:
        rsi_1h = get_rsi(df_1h, RSI_PERIOD_1H, timeframe="intraday")
        if rsi_1h is not None:
            for signal in detect_divergences(df_1h, rsi_1h, timeframe="1H", stock=ticker,
                                             confirmed=confirmed):
                if _should_include(signal, direction, now, existing_keys):
                    new_alerts.append(signal)
                    existing_keys.add(_alert_key(signal))

    return new_alerts


def _should_include(
    signal: dict,
    allowed_direction: str,
    now: pd.Timestamp,
    existing_keys: set[tuple],
) -> bool:
    """Filter: direction match, alert window, not duplicate."""
    if allowed_direction != "BOTH" and signal["direction"] != allowed_direction:
        return False
    # Only include alerts whose candle timestamp is on today's date
    # and within the alert window. Checking the date prevents signals
    # from prior days resurfacing (detect_divergences uses multi-day
    # history for RSI warm-up but should only fire on today's candles).
    try:
        sig_ts = pd.Timestamp(signal["timestamp"])
        if sig_ts.tzinfo is None:
            sig_ts = sig_ts.tz_localize(IST)
        if sig_ts.date() != now.date():
            return False
        if not is_in_alert_window(sig_ts):
            return False
    except Exception:
        return False
    if _alert_key(signal) in existing_keys:
        return False
    return True


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_level1_scan(
    bullish_watchlist: Sequence[str],
    bearish_watchlist: Sequence[str],
    now: pd.Timestamp | None = None,
    existing_alerts: list[dict] | None = None,
    expiry_calendar: dict[str, list[str]] | None = None,
) -> list[dict]:
    """
    Single scan cycle of the Level 1 alert engine.

    Fetches 15-min data for every watchlist stock, runs divergence detection
    on 15-min and 1H, and returns NEW alert payloads only.

    Parameters
    ----------
    bullish_watchlist  : tickers qualified as bullish in pre-market scan
    bearish_watchlist  : tickers qualified as bearish in pre-market scan
    now                : scan timestamp (defaults to current IST time)
    existing_alerts    : alerts already fired today (for deduplication)
    expiry_calendar    : output of load_expiry_calendar()

    Returns
    -------
    List of new Level 1 alert dicts. Caller is responsible for appending
    these to existing_alerts and calling save_state().
    """
    if now is None:
        now = pd.Timestamp(datetime.now(tz=IST))
    if existing_alerts is None:
        existing_alerts = []
    if expiry_calendar is None:
        expiry_calendar = load_expiry_calendar()

    if check_kill_switch():
        return []

    if not is_in_alert_window(now):
        logger.info("Outside alert window (%s–%s) — skipping scan", ALERT_START, ALERT_CUTOFF)
        return []

    existing_keys = {_alert_key(a) for a in existing_alerts}

    # Build a unified scan list: ticker → allowed direction
    scan_targets: dict[str, str] = {}
    for t in bullish_watchlist:
        scan_targets[t] = "BULLISH"
    for t in bearish_watchlist:
        if t in scan_targets:
            scan_targets[t] = "BOTH"   # on both lists
        else:
            scan_targets[t] = "BEARISH"

    all_new: list[dict] = []
    date_str = now.strftime("%Y%m%d")

    for ticker, direction in scan_targets.items():
        if is_expiry_excluded(ticker, now, expiry_calendar):
            logger.info("%s: expiry exclusion before 10:00 — skipping", ticker)
            continue

        logger.info("Scanning %s (%s) …", ticker, direction)
        df_15min = fetch_15min(ticker)
        if df_15min is None:
            continue

        new = _scan_ticker(ticker, direction, df_15min, now, existing_keys)

        for alert in new:
            all_new.append(alert)
            # Persist after every individual alert (crash recovery)
            save_state(existing_alerts + all_new, date_str)
            logger.info(
                "Level 1 alert: %s %s on %s at %s (RSI gap %.1f)",
                alert["direction"], alert["stock"], alert["timeframe"],
                alert["timestamp"], alert["rsi_gap"],
            )

    return all_new


# ---------------------------------------------------------------------------
# Phase 1 convenience wrapper
# ---------------------------------------------------------------------------

def fetch_and_scan(
    bullish_watchlist: Sequence[str],
    bearish_watchlist: Sequence[str],
    scan_date: str | None = None,
) -> list[dict]:
    """
    Phase 1 helper: load today's state (crash recovery), run one scan
    cycle at end-of-day (or scan_date 15:00 IST), return all new alerts.

    scan_date: "YYYY-MM-DD" — defaults to today.
    """
    date_str = scan_date or datetime.now(tz=IST).strftime("%Y%m%d")
    # Parse scan_date into a timestamp 1 minute before ALERT_CUTOFF.
    # The window check is t < ALERT_CUTOFF (exclusive), so using exactly
    # 15:00 would reject the scan immediately.
    if scan_date:
        cut_h, cut_m = _parse_hhmm(ALERT_CUTOFF)
        now = (
            pd.Timestamp(scan_date, tz=IST)
            .replace(hour=cut_h, minute=cut_m)
            - pd.Timedelta(minutes=1)
        )
    else:
        now = pd.Timestamp(datetime.now(tz=IST))

    existing = load_state(date_str)
    new = run_level1_scan(
        bullish_watchlist,
        bearish_watchlist,
        now=now,
        existing_alerts=existing,
        expiry_calendar=load_expiry_calendar(),
    )
    return existing + new
