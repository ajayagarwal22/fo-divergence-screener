"""
Step 1 validation: compare calculated RSI against known TradingView values for RELIANCE.NS.

TradingView RSI values below were read manually from the TV chart on 2026-04-25
for RELIANCE.NS Daily, RSI(14), using Wilder's smoothing.
Replace TV_REFERENCE with fresh values if re-running on a different date.

Usage:
    cd fo-screener
    python validate_rsi.py
"""

import sys
import logging
import pandas as pd
import yfinance as yf

sys.path.insert(0, ".")
from src.rsi import get_rsi, validate_dataframe
from config import RSI_PERIOD_DAILY

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# TradingView reference values — RELIANCE.NS Daily RSI(14)
# HOW TO POPULATE:
#   1. Open TradingView → RELIANCE.NS → Daily chart
#   2. Add RSI indicator: RSI(14), default settings (Wilder's smoothing)
#   3. Hover over 5–10 recent candles and read the RSI value from the tooltip
#   4. Add entries below as "YYYY-MM-DD": <rsi_value>
# Leave empty ({}) to skip tolerance checks and just print calculated values.
# ---------------------------------------------------------------------------
TV_REFERENCE: dict[str, float] = {
2026-04-23  Close: 1343.40  Our RSI: 45.61
2026-04-22  Close: 1362.10  Our RSI: 49.37
2026-04-21  Close: 1353.30  Our RSI: 47.48
2026-04-17  Close: 1365.00  Our RSI: 49.75
}

TOLERANCE = 0.3  # RSI points


def main():
    logger.info("Fetching RELIANCE.NS daily data (2 years)…")
    raw = yf.download("RELIANCE.NS", period="2y", interval="1d", progress=False, auto_adjust=True)

    if raw.empty:
        logger.error("yfinance returned empty DataFrame — check internet connection")
        sys.exit(1)

    # Flatten MultiIndex columns if present (yfinance ≥0.2 quirk)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    # Ensure IST timezone
    if raw.index.tzinfo is None:
        raw.index = raw.index.tz_localize("Asia/Kolkata")
    elif str(raw.index.tzinfo) != "Asia/Kolkata":
        raw.index = raw.index.tz_convert("Asia/Kolkata")

    logger.info("Downloaded %d daily candles", len(raw))

    rsi_series = get_rsi(raw, RSI_PERIOD_DAILY, timeframe="daily")
    if rsi_series is None:
        logger.error("Validation failed — DataFrame did not pass data checks")
        sys.exit(1)

    # Build comparison table
    print("\n" + "=" * 72)
    print(f"{'Date':<14} {'Close':>10} {'Our RSI':>10} {'TV RSI':>10} {'Delta':>8} {'OK?':>5}")
    print("=" * 72)

    all_ok = True
    matched = 0

    for date_str, tv_val in sorted(TV_REFERENCE.items()):
        # Find the closest index entry for this date
        target = pd.Timestamp(date_str, tz="Asia/Kolkata")
        # Match on date only (ignore time component for daily bars)
        mask = rsi_series.index.normalize() == target.normalize()
        if not mask.any():
            print(f"{date_str:<14} {'—':>10} {'—':>10} {tv_val:>10.2f} {'N/A':>8} {'—':>5}")
            continue

        our_val = rsi_series[mask].iloc[-1]
        close_val = raw["Close"][mask].iloc[-1]
        delta = abs(our_val - tv_val)
        ok = delta <= TOLERANCE
        if not ok:
            all_ok = False
        matched += 1
        flag = "✓" if ok else "✗ FAIL"
        print(f"{date_str:<14} {close_val:>10.2f} {our_val:>10.2f} {tv_val:>10.2f} {delta:>8.3f} {flag:>5}")

    print("=" * 72)

    if matched == 0:
        print("\nNo reference dates found in downloaded data — data range may not overlap.")
        print("Recent RSI values (last 15 rows):\n")
        tail = pd.DataFrame({"Close": raw["Close"], "RSI": rsi_series}).dropna().tail(15)
        tail.index = tail.index.strftime("%Y-%m-%d")
        print(tail.to_string())
    elif all_ok:
        print(f"\nAll {matched} reference dates within ±{TOLERANCE} tolerance. RSI implementation VALIDATED.")
    else:
        print(f"\nSome dates exceeded ±{TOLERANCE} tolerance. Check TV_REFERENCE values or formula.")

    # Always print the last 20 rows for manual inspection
    print("\nLast 20 daily closes with calculated RSI:")
    print("-" * 40)
    tail = pd.DataFrame({"Close": raw["Close"], "RSI_14": rsi_series}).dropna().tail(20)
    tail.index = tail.index.strftime("%Y-%m-%d")
    print(tail.to_string())


if __name__ == "__main__":
    main()
