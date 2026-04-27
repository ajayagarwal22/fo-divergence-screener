"""
Step 5 validation: run the pre-market watchlist scanner against the 15-stock
test universe and print results.

Usage:
    cd fo-screener
    python validate_watchlist.py

Expected output on the 15-stock universe: 5–10 stocks per direction.
"""

import sys
import logging

sys.path.insert(0, ".")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)

from config import TEST_UNIVERSE
from src.watchlist import scan_watchlist


def main():
    print(f"\nScanning {len(TEST_UNIVERSE)} stocks …\n")
    bullish, bearish = scan_watchlist(TEST_UNIVERSE)

    print("\n" + "=" * 50)
    print(f"BULLISH watchlist ({len(bullish)} stocks):")
    for t in bullish:
        print(f"  {t}")

    print(f"\nBEARISH watchlist ({len(bearish)} stocks):")
    for t in bearish:
        print(f"  {t}")

    ranging = [t for t in TEST_UNIVERSE if t not in bullish and t not in bearish]
    print(f"\nRANGING / skipped ({len(ranging)} stocks):")
    for t in ranging:
        print(f"  {t}")
    print("=" * 50)


if __name__ == "__main__":
    main()
