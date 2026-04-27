"""
Alert expiry manager.

Tracks the 5-min candle lifetime of each active Level 1 alert.
After a Level 1 alert fires, every 5-min close that passes without a
Level 2 trigger increments expiry_candle_count. When the count reaches
LEVEL2_EXPIRY_CANDLES the alert is marked EXPIRED. Any alert still
ACTIVE at or after 15:00 IST (ALERT_CUTOFF) is marked EXPIRED_EOD.

Caller contract:
  - Call tick_expiry() AFTER running the Level 2 scan for that 5-min
    close, so TRIGGERED alerts are already marked before this runs.
  - Pass the full alert list (all statuses); only ACTIVE ones are touched.
"""

import logging
from pathlib import Path

import pandas as pd
import pytz

from config import ALERT_CUTOFF, LEVEL2_EXPIRY_CANDLES
from src.alert_level1 import _parse_hhmm, save_state

logger = logging.getLogger(__name__)

IST = pytz.timezone("Asia/Kolkata")
_LOG_DIR = Path("logs")


def _log_path(date_str: str) -> Path:
    _LOG_DIR.mkdir(exist_ok=True)
    return _LOG_DIR / f"expired_{date_str}.txt"


def _append_expiry_log(alert: dict, now: pd.Timestamp, date_str: str) -> None:
    line = (
        f"{now} | {alert['status']} | "
        f"{alert['stock']} {alert['direction']} {alert['timeframe']} "
        f"@ {alert['timestamp']} "
        f"(candles: {alert['expiry_candle_count']})\n"
    )
    try:
        with _log_path(date_str).open("a") as f:
            f.write(line)
    except Exception as exc:
        logger.warning("Failed to write expiry log: %s", exc)


def _is_past_cutoff(now: pd.Timestamp) -> bool:
    """Return True if now is at or after ALERT_CUTOFF (15:00 IST)."""
    cut_h, cut_m = _parse_hhmm(ALERT_CUTOFF)
    cutoff = now.replace(hour=cut_h, minute=cut_m, second=0, microsecond=0)
    return now >= cutoff


def tick_expiry(
    alerts: list[dict],
    now: pd.Timestamp,
    date_str: str,
) -> list[dict]:
    """
    Advance expiry tracking by one 5-min tick for all ACTIVE Level 1 alerts.

    Call this after the Level 2 scan on each 5-min candle close. Only
    ACTIVE alerts are touched; TRIGGERED/EXPIRED/EXPIRED_EOD are skipped.

    Parameters
    ----------
    alerts   : Full alert list (mixed statuses).
    now      : Timestamp of the current 5-min close (IST).
    date_str : "YYYYMMDD" for state and log file naming.

    Returns
    -------
    The same list (mutated in-place) with newly expired alerts updated.
    """
    past_cutoff = _is_past_cutoff(now)
    changed = False

    for alert in alerts:
        if alert.get("status") != "ACTIVE":
            continue

        if past_cutoff:
            alert["status"] = "EXPIRED_EOD"
            _append_expiry_log(alert, now, date_str)
            logger.info(
                "EOD expiry: %s %s %s (candles=%d)",
                alert["stock"], alert["direction"], alert["timeframe"],
                alert.get("expiry_candle_count", 0),
            )
            changed = True
        else:
            alert["expiry_candle_count"] = alert.get("expiry_candle_count", 0) + 1
            if alert["expiry_candle_count"] >= LEVEL2_EXPIRY_CANDLES:
                alert["status"] = "EXPIRED"
                _append_expiry_log(alert, now, date_str)
                logger.info(
                    "Candle expiry: %s %s %s (candles=%d)",
                    alert["stock"], alert["direction"], alert["timeframe"],
                    alert["expiry_candle_count"],
                )
                changed = True

    if changed:
        save_state(alerts, date_str)

    return alerts
