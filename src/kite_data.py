"""
Phase 2 data layer — Zerodha Kite Connect.

Drop-in replacements for the yfinance fetch functions used in watchlist.py,
alert_level1.py, and alert_level2.py. All detection logic is unchanged;
only the data source swaps.

Authentication
--------------
Reads KITE_API_KEY and KITE_API_SECRET from .env.
The access token is generated once per day via Zerodha OAuth and saved to
state/kite_session.json. Call authenticate_kite() at process startup.

Typical startup sequence:
    kite = get_kite_client()
    if kite is None:
        # first run of the day — trigger OAuth login
        kite = authenticate_kite(request_token="<from redirect URL>")

Symbol convention
-----------------
Functions accept tickers in yfinance format (e.g. "RELIANCE.NS").
The .NS suffix is stripped before looking up the Kite instrument token.

OHLCV DataFrame format (same as yfinance equivalents)
------------------------------------------------------
    - Index: DatetimeIndex, IST-aware (Asia/Kolkata)
    - Columns: Open, High, Low, Close, Volume  (float / int)

Live candle (WebSocket)
-----------------------
For the current (still-forming) 5-min candle use KiteTicker. A basic
example is provided in run_live_ticker(). Full integration into the main
loop is left for Phase 2 deployment.
"""

import json
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytz
from dotenv import load_dotenv
from kiteconnect import KiteConnect, KiteTicker

load_dotenv()

logger = logging.getLogger(__name__)

IST = pytz.timezone("Asia/Kolkata")
_STATE_DIR = Path("state")
_SESSION_FILE = _STATE_DIR / "kite_session.json"

# Cached instrument token map: "RELIANCE" -> instrument_token (int)
_instrument_cache: dict[str, int] = {}


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------

def _get_api_key() -> str | None:
    return os.getenv("KITE_API_KEY")


def _get_api_secret() -> str | None:
    return os.getenv("KITE_API_SECRET")


def save_session(access_token: str) -> None:
    """Persist today's access token to state/kite_session.json."""
    _STATE_DIR.mkdir(exist_ok=True)
    data = {
        "access_token": access_token,
        "date": datetime.now(tz=IST).strftime("%Y-%m-%d"),
    }
    _SESSION_FILE.write_text(json.dumps(data))
    logger.info("Kite session saved")


def load_session() -> str | None:
    """
    Return today's access token from disk, or None if missing/stale.
    A session is stale if it was saved on a different calendar date.
    """
    if not _SESSION_FILE.exists():
        return None
    try:
        data = json.loads(_SESSION_FILE.read_text())
        saved_date = data.get("date", "")
        today = datetime.now(tz=IST).strftime("%Y-%m-%d")
        if saved_date != today:
            logger.info("Kite session is stale (saved %s, today %s)", saved_date, today)
            return None
        return data.get("access_token")
    except Exception as exc:
        logger.warning("Failed to load Kite session: %s", exc)
        return None


def get_kite_client() -> KiteConnect | None:
    """
    Return an authenticated KiteConnect instance using the saved session,
    or None if no valid session exists (re-authentication needed).
    """
    api_key = _get_api_key()
    if not api_key:
        logger.warning("KITE_API_KEY not set in .env")
        return None

    access_token = load_session()
    if not access_token:
        return None

    kite = KiteConnect(api_key=api_key)
    kite.set_access_token(access_token)
    return kite


def authenticate_kite(request_token: str) -> KiteConnect | None:
    """
    Complete the OAuth flow using a request_token from the Kite redirect URL.

    Steps to get the request_token each morning:
      1. Open the login URL printed by get_login_url() in a browser.
      2. Log in with Zerodha credentials.
      3. You'll be redirected to your app's redirect URL. Copy the
         request_token query parameter from that URL.
      4. Pass it here.

    Returns an authenticated KiteConnect instance and saves the session.
    """
    api_key    = _get_api_key()
    api_secret = _get_api_secret()
    if not api_key or not api_secret:
        logger.error("KITE_API_KEY or KITE_API_SECRET not set in .env")
        return None

    kite = KiteConnect(api_key=api_key)
    try:
        data = kite.generate_session(request_token, api_secret=api_secret)
        access_token = data["access_token"]
        kite.set_access_token(access_token)
        save_session(access_token)
        logger.info("Kite authenticated successfully")
        return kite
    except Exception as exc:
        logger.error("Kite authentication failed: %s", exc)
        return None


def get_login_url() -> str | None:
    """Print (and return) the Zerodha OAuth login URL for today's session."""
    api_key = _get_api_key()
    if not api_key:
        logger.warning("KITE_API_KEY not set")
        return None
    kite = KiteConnect(api_key=api_key)
    url = kite.login_url()
    print(f"Open this URL to log in:\n  {url}")
    return url


# ---------------------------------------------------------------------------
# Instrument token lookup
# ---------------------------------------------------------------------------

def _clean_symbol(ticker: str) -> str:
    """Strip exchange suffix: 'RELIANCE.NS' → 'RELIANCE'."""
    return ticker.upper().split(".")[0]


def get_instrument_token(kite: KiteConnect, ticker: str) -> int | None:
    """
    Look up the NSE instrument_token for a ticker like 'RELIANCE.NS'.
    Results are cached in-process to avoid repeated API calls.
    Returns None if the symbol is not found.
    """
    symbol = _clean_symbol(ticker)
    if symbol in _instrument_cache:
        return _instrument_cache[symbol]

    try:
        instruments = kite.instruments("NSE")
    except Exception as exc:
        logger.warning("Failed to fetch instrument list: %s", exc)
        return None

    for inst in instruments:
        if inst["tradingsymbol"] == symbol and inst["segment"] == "NSE":
            _instrument_cache[symbol] = inst["instrument_token"]
            return inst["instrument_token"]

    logger.warning("%s: not found in NSE instrument list", ticker)
    return None


# ---------------------------------------------------------------------------
# OHLCV normalisation
# ---------------------------------------------------------------------------

def _to_dataframe(records: list[dict]) -> pd.DataFrame:
    """
    Convert kite.historical_data() output to a yfinance-compatible DataFrame.

    Kite returns: [{'date': datetime, 'open': ..., 'high': ..., 'low': ...,
                    'close': ..., 'volume': ...}, ...]
    """
    if not records:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    df = pd.DataFrame(records)
    df = df.rename(columns={
        "date": "timestamp",
        "open": "Open", "high": "High", "low": "Low",
        "close": "Close", "volume": "Volume",
    })
    df = df[["timestamp", "Open", "High", "Low", "Close", "Volume"]]

    # Kite datetime objects may be naive IST or tz-aware UTC depending on
    # the SDK version — normalise to IST consistently.
    def _to_ist(ts):
        if isinstance(ts, str):
            ts = pd.Timestamp(ts)
        if isinstance(ts, datetime):
            ts = pd.Timestamp(ts)
        if ts.tzinfo is None:
            return ts.tz_localize(IST)
        return ts.tz_convert(IST)

    df["timestamp"] = df["timestamp"].apply(_to_ist)
    df = df.set_index("timestamp").sort_index()
    return df


# ---------------------------------------------------------------------------
# Fetch functions — drop-in replacements for yfinance equivalents
# ---------------------------------------------------------------------------

def fetch_daily_kite(
    ticker: str,
    kite: KiteConnect | None = None,
) -> pd.DataFrame | None:
    """
    Fetch 1D OHLCV for the last 400 calendar days.
    Drop-in replacement for fetch_daily() in watchlist.py.
    """
    if kite is None:
        kite = get_kite_client()
    if kite is None:
        logger.warning("%s: Kite client not available", ticker)
        return None

    token = get_instrument_token(kite, ticker)
    if token is None:
        return None

    end   = datetime.now(tz=IST)
    start = end - timedelta(days=400)
    try:
        records = kite.historical_data(
            token,
            from_date=start.strftime("%Y-%m-%d"),
            to_date=end.strftime("%Y-%m-%d"),
            interval="day",
        )
        df = _to_dataframe(records)
        if df.empty:
            logger.warning("%s: empty daily DataFrame from Kite", ticker)
            return None
        return df
    except Exception as exc:
        logger.warning("%s: daily fetch error — %s", ticker, exc)
        return None


def fetch_1h_kite(
    ticker: str,
    kite: KiteConnect | None = None,
) -> pd.DataFrame | None:
    """
    Fetch 1H OHLCV for the last 65 calendar days.
    Drop-in replacement for fetch_1h() in watchlist.py.
    """
    if kite is None:
        kite = get_kite_client()
    if kite is None:
        logger.warning("%s: Kite client not available", ticker)
        return None

    token = get_instrument_token(kite, ticker)
    if token is None:
        return None

    end   = datetime.now(tz=IST)
    start = end - timedelta(days=65)
    try:
        records = kite.historical_data(
            token,
            from_date=start.strftime("%Y-%m-%d"),
            to_date=end.strftime("%Y-%m-%d"),
            interval="60minute",
        )
        df = _to_dataframe(records)
        if df.empty:
            logger.warning("%s: empty 1H DataFrame from Kite", ticker)
            return None
        return df
    except Exception as exc:
        logger.warning("%s: 1H fetch error — %s", ticker, exc)
        return None


def fetch_15min_kite(
    ticker: str,
    lookback_days: int = 15,
    kite: KiteConnect | None = None,
) -> pd.DataFrame | None:
    """
    Fetch 15-min OHLCV for the last `lookback_days` calendar days.
    Drop-in replacement for fetch_15min() in alert_level1.py.
    """
    if kite is None:
        kite = get_kite_client()
    if kite is None:
        logger.warning("%s: Kite client not available", ticker)
        return None

    token = get_instrument_token(kite, ticker)
    if token is None:
        return None

    end   = datetime.now(tz=IST)
    start = end - timedelta(days=lookback_days)
    try:
        records = kite.historical_data(
            token,
            from_date=start.strftime("%Y-%m-%d"),
            to_date=end.strftime("%Y-%m-%d"),
            interval="15minute",
        )
        df = _to_dataframe(records)
        if df.empty:
            logger.warning("%s: empty 15-min DataFrame from Kite", ticker)
            return None
        return df
    except Exception as exc:
        logger.warning("%s: 15-min fetch error — %s", ticker, exc)
        return None


def fetch_5min_kite(
    ticker: str,
    lookback_days: int = 7,
    kite: KiteConnect | None = None,
) -> pd.DataFrame | None:
    """
    Fetch 5-min OHLCV for the last `lookback_days` calendar days.
    Drop-in replacement for fetch_5min() in alert_level2.py.
    """
    if kite is None:
        kite = get_kite_client()
    if kite is None:
        logger.warning("%s: Kite client not available", ticker)
        return None

    token = get_instrument_token(kite, ticker)
    if token is None:
        return None

    end   = datetime.now(tz=IST)
    start = end - timedelta(days=lookback_days)
    try:
        records = kite.historical_data(
            token,
            from_date=start.strftime("%Y-%m-%d"),
            to_date=end.strftime("%Y-%m-%d"),
            interval="5minute",
        )
        df = _to_dataframe(records)
        if df.empty:
            logger.warning("%s: empty 5-min DataFrame from Kite", ticker)
            return None
        return df
    except Exception as exc:
        logger.warning("%s: 5-min fetch error — %s", ticker, exc)
        return None


# ---------------------------------------------------------------------------
# Live candle — WebSocket stub
# ---------------------------------------------------------------------------

def run_live_ticker(
    tokens: list[int],
    on_tick,
    kite: KiteConnect | None = None,
) -> KiteTicker | None:
    """
    Start a KiteTicker WebSocket for real-time tick data on the given
    instrument tokens. Returns the KiteTicker instance (already connected).

    on_tick(ws, ticks): callback invoked on each tick batch.
      ticks is a list of dicts with keys: instrument_token, last_price,
      last_traded_quantity, ohlc, etc.

    Typical use: subscribe to the 5-min universe tokens, accumulate ticks
    in a running OHLCV buffer, and fire the Level 2 scan when a candle closes.
    Full aggregation logic is left to the caller — this function only handles
    authentication and connection setup.
    """
    api_key = _get_api_key()
    if not api_key:
        logger.warning("KITE_API_KEY not set — cannot start ticker")
        return None

    if kite is None:
        kite = get_kite_client()
    if kite is None:
        logger.warning("No active Kite session — cannot start ticker")
        return None

    access_token = kite.access_token
    ticker = KiteTicker(api_key, access_token)

    def _on_connect(ws, response):
        ws.subscribe(tokens)
        ws.set_mode(ws.MODE_FULL, tokens)

    ticker.on_connect = _on_connect
    ticker.on_ticks   = on_tick
    ticker.connect(threaded=True)
    logger.info("KiteTicker started for %d tokens", len(tokens))
    return ticker
