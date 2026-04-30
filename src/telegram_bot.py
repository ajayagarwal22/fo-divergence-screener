"""
Telegram notification sender.

Reads TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from a .env file in the
project root (via python-dotenv). If either is missing all send calls
log a warning and no-op rather than crashing.

Usage in the main loop:
    from src.telegram_bot import queue_message, flush_queue
    from src.telegram_bot import format_level1_alert, format_level2_alert, format_expiry_alert

    queue_message(format_level1_alert(alert))
    queue_message(format_level2_alert(result))
    flush_queue()   # drains queue, 1-second pause after each send
"""

import logging
import os
import time

import requests
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

_SEND_DELAY_SECONDS = 1.0

_message_queue: list[str] = []


# ---------------------------------------------------------------------------
# Message formatters
# ---------------------------------------------------------------------------

def format_level1_alert(alert: dict) -> str:
    """Format a Level 1 divergence alert payload as a Telegram message."""
    vol_str = "Yes" if alert.get("volume_declining") else "No"
    return (
        f"[LEVEL 1 ALERT]\n"
        f"Stock:         {alert['stock']}\n"
        f"Direction:     {alert['direction']}\n"
        f"Timeframe:     {alert['timeframe']}\n"
        f"RSI Gap:       {alert['rsi_gap']:.1f} pts"
        f"  ({alert['rsi_low_1']:.1f} -> {alert['rsi_low_2']:.1f})\n"
        f"Vol Declining: {vol_str}\n"
        f"Time:          {alert['timestamp']}"
    )


def format_level2_alert(alert: dict) -> str:
    """Format a Level 2 entry trigger payload as a Telegram message."""
    return (
        f"[LEVEL 2 ENTRY]\n"
        f"Stock:      {alert['stock']}\n"
        f"Direction:  {alert['direction']}\n"
        f"Entry:      {alert['entry_close']}\n"
        f"Stop Loss:  {alert.get('stop_loss', '—')}\n"
        f"Strike:     {alert.get('atm_strike', '—')} {alert.get('option_type', '')}  "
        f"(ITM: {alert.get('itm_strike', '—')} {alert.get('option_type', '')})\n"
        f"Expiry:     {alert.get('expiry', '—')}\n"
        f"Volume:     {alert['volume']:,}  (SMA: {int(alert['volume_20sma']):,})\n"
        f"VWAP:       {alert['vwap']}  ({alert['vwap_status']})\n"
        f"RSI 5min:   {alert['rsi_5min']}\n"
        f"Time:       {alert['timestamp']}\n"
        f"L1 Time:    {alert['level1_timestamp']}"
    )


def format_exit_alert(alert: dict) -> str:
    """Format an exit signal as a Telegram message."""
    return (
        f"[EXIT SIGNAL]\n"
        f"Stock:      {alert['stock']}\n"
        f"Direction:  {alert['direction']}\n"
        f"Entry:      {alert.get('entry_close', '—')}\n"
        f"Exit:       {alert.get('exit_price', '—')}\n"
        f"Reason:     {alert.get('exit_reason', '—')}\n"
        f"Time:       {alert.get('exit_timestamp', '—')}"
    )


def format_expiry_alert(alert: dict) -> str:
    """Format an expiry notification (EXPIRED or EXPIRED_EOD) as a Telegram message."""
    status = alert.get("status", "EXPIRED")
    count  = alert.get("expiry_candle_count", 0)
    reason = (
        f"{status} (end of day)"
        if status == "EXPIRED_EOD"
        else f"{status} ({count} candles passed)"
    )
    return (
        f"[ALERT EXPIRED]\n"
        f"Stock:      {alert['stock']}\n"
        f"Direction:  {alert['direction']}\n"
        f"Timeframe:  {alert['timeframe']}\n"
        f"Reason:     {reason}\n"
        f"L1 Time:    {alert['timestamp']}"
    )


# ---------------------------------------------------------------------------
# Send primitives
# ---------------------------------------------------------------------------

def send_message(text: str) -> bool:
    """
    Send a single text message to the configured Telegram chat.

    Reads TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from env on every call
    so that tests can patch os.environ without reloading the module.

    Returns True on success, False on any failure.
    """
    token   = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")

    if not token or not chat_id:
        logger.warning("Telegram credentials not configured — message not sent")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={"chat_id": chat_id, "text": text},
            timeout=10,
        )
        if not resp.ok:
            logger.warning(
                "Telegram API error %s: %s", resp.status_code, resp.text[:200]
            )
            return False
        return True
    except Exception as exc:
        logger.warning("Telegram send failed: %s", exc)
        return False


# ---------------------------------------------------------------------------
# Queue and flush
# ---------------------------------------------------------------------------

def queue_message(text: str) -> None:
    """Add a formatted message to the send queue."""
    _message_queue.append(text)


def flush_queue() -> int:
    """
    Drain the send queue, sleeping _SEND_DELAY_SECONDS after each send.
    Failed sends are discarded (not re-queued).

    Returns the number of messages successfully sent.
    """
    sent = 0
    while _message_queue:
        text = _message_queue.pop(0)
        if send_message(text):
            sent += 1
        time.sleep(_SEND_DELAY_SECONDS)
    return sent
