#!/usr/bin/env python3
"""
Daily entrypoint for the F&O Divergence Screener.

Usage:
    python run_live.py

Morning flow:
  1. If no valid Kite session exists → print OAuth URL, prompt for request_token
  2. Authenticate with Kite and save session (valid for rest of day)
  3. Start LiveSession: resolve tokens, warm-up fetch, connect WebSocket
  4. Poll candle events every second from 09:15 until 15:30 IST
  5. Check PAUSE.flag each iteration — touch to pause, delete to resume
  6. On Ctrl+C or market close → flush candles, stop WebSocket, send final messages
"""

import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import pytz

from config import MARKET_CLOSE, TEST_UNIVERSE
from src.kite_data import authenticate_kite, get_kite_client, get_login_url
from src.kite_live import LiveSession

Path("logs").mkdir(exist_ok=True)
Path("state").mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/screener.log"),
    ],
)
logger = logging.getLogger(__name__)

IST        = pytz.timezone("Asia/Kolkata")
PAUSE_FLAG = Path("PAUSE.flag")


# ---------------------------------------------------------------------------

def _get_or_authenticate():
    kite = get_kite_client()
    if kite:
        logger.info("Using saved Kite session")
        return kite

    url = get_login_url()
    if not url:
        sys.exit("ERROR: KITE_API_KEY not set in .env")

    print()
    print("Open the URL above in your browser, log in with your Zerodha")
    print("credentials, then copy the request_token from the redirect URL.")
    print("  Example redirect: https://yourapp.com/?request_token=XXXXX&action=login")
    print()
    request_token = input("Paste request_token here: ").strip()
    if not request_token:
        sys.exit("No request_token provided — aborting")

    kite = authenticate_kite(request_token)
    if kite is None:
        sys.exit("Authentication failed — check KITE_API_KEY / KITE_API_SECRET in .env")

    return kite


def _past_market_close() -> bool:
    now  = datetime.now(tz=IST)
    h, m = map(int, MARKET_CLOSE.split(":"))
    return now.hour > h or (now.hour == h and now.minute >= m)


# ---------------------------------------------------------------------------

def main():
    kite = _get_or_authenticate()

    session = LiveSession(kite, TEST_UNIVERSE)
    if not session.startup():
        sys.exit("LiveSession startup failed — check logs")

    logger.info("Screener is live. Ctrl+C to stop, or touch PAUSE.flag to pause.")

    try:
        while not _past_market_close():
            if PAUSE_FLAG.exists():
                logger.info("PAUSE.flag detected — sleeping 30 s")
                time.sleep(30)
                continue
            session.process_candle_events()
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received")
    finally:
        logger.info("Shutting down …")
        session.stop()
        logger.info("Done")


if __name__ == "__main__":
    main()
