"""
Step 6 validation: fetch 5-min RELIANCE.NS data and compare VWAP against
TradingView candle-by-candle, including running cumulation detail.

Usage:
    cd fo-screener
    python validate_vwap.py [YYYY-MM-DD]
"""

import sys
import logging
import pandas as pd
import pytz
import yfinance as yf
from datetime import datetime, timedelta

logging.basicConfig(level=logging.WARNING)

IST = pytz.timezone("Asia/Kolkata")
MARKET_OPEN = pd.Timestamp("09:15").time()


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def _to_ist(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if index.tzinfo is None:
        return index.tz_localize(IST, ambiguous="infer", nonexistent="shift_forward")
    tz_str = str(index.tzinfo)
    if "Kolkata" in tz_str or "Calcutta" in tz_str:
        return index
    return index.tz_convert(IST)


def fetch_5min(date_str: str | None) -> tuple[pd.DataFrame, object]:
    end   = datetime.now(tz=IST) + timedelta(days=1)
    start = end - timedelta(days=7)

    raw = yf.download(
        "RELIANCE.NS",
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        interval="5m",
        progress=False,
        auto_adjust=False,
    )
    raw = _flatten_columns(raw)
    if "Adj Close" in raw.columns:
        raw = raw.drop(columns=["Adj Close"])

    raw_tz = raw.index.tzinfo
    raw.index = _to_ist(raw.index)

    available = sorted(set(raw.index.date))
    target = pd.Timestamp(date_str).date() if date_str else available[-1]
    if target not in available:
        print(f"Date {target} not in available dates: {[str(d) for d in available]}")
        sys.exit(1)

    return raw[raw.index.date == target].copy(), raw_tz


def main():
    date_arg = sys.argv[1] if len(sys.argv) > 1 else None
    day_df, raw_tz = fetch_5min(date_arg)
    target = day_df.index[0].date()

    print(f"\nRELIANCE.NS  |  5-min  |  {target}")
    print(f"yfinance raw tz: {raw_tz}  →  converted to IST")
    print(f"First candle: {day_df.index[0].strftime('%H:%M')}  "
          f"Last candle: {day_df.index[-1].strftime('%H:%M')}  "
          f"Total candles: {len(day_df)}\n")

    # --- Step-by-step cumulation table ---
    # Shows running cum_tpvol, cum_vol, VWAP so any divergence can be traced
    trading = day_df[day_df.index.time >= MARKET_OPEN]

    print("Step-by-step VWAP accumulation (compare Volume and VWAP against TradingView):")
    print("=" * 100)
    print(f"{'Time':<8} {'High':>8} {'Low':>8} {'Close':>8} {'TP':>8} "
          f"{'Volume':>11} {'CumVol':>13} {'CumTPVol':>14} {'VWAP':>9}")
    print("-" * 100)

    cum_vol   = 0.0
    cum_tpvol = 0.0

    for ts in trading.index:
        h = float(day_df.loc[ts, "High"])
        l = float(day_df.loc[ts, "Low"])
        c = float(day_df.loc[ts, "Close"])
        raw_v = day_df.loc[ts, "Volume"]
        v = 0.0 if (raw_v != raw_v or raw_v is None) else float(raw_v)  # NaN → 0
        tp = (h + l + c) / 3

        cum_vol   += v
        cum_tpvol += tp * v if v > 0 else 0.0   # skip NaN-TP * 0-vol products
        vwap = cum_tpvol / cum_vol if cum_vol > 0 else float("nan")

        print(f"{ts.strftime('%H:%M'):<8} {h:>8.2f} {l:>8.2f} {c:>8.2f} {tp:>8.2f} "
              f"{int(v):>11,} {int(cum_vol):>13,} {cum_tpvol:>14.0f} {vwap:>9.2f}")

    print("=" * 100)
    print("\nDiagnosis guide:")
    print("  • If VWAP at 09:15 is wrong  → anchor mismatch (TV may include 09:00 pre-open candle)")
    print("  • If VWAP starts correct but drifts → Volume in this table ≠ TradingView volume")
    print("  • If Volume matches TV exactly but VWAP still drifts → file a bug")


if __name__ == "__main__":
    main()
