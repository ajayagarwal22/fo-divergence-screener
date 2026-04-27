#!/usr/bin/env python3
"""
Phase 1 validation run.

Scans the TEST_UNIVERSE for Level 1 divergences across 5 recent trading
dates. All 15 stocks are treated as both bullish and bearish candidates
(direction="BOTH") — a reasonable approximation since the pre-market
watchlist filter uses current-day trend data and can't be back-applied
to historical dates.

Target: 3–8 Level 1 alerts per day across all stocks.
  > 15/day → increase RSI_GAP_MIN_15MIN by 2, RSI_GAP_MIN_1H by 2
  < 2/day  → decrease RSI_GAP_MIN_15MIN by 1, RSI_GAP_MIN_1H by 1

Results are written to CALIBRATION_LOG.md.
"""

import logging
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, ".")

from config import RSI_GAP_MIN_15MIN, RSI_GAP_MIN_1H, TEST_UNIVERSE
from src.alert_level1 import fetch_and_scan

# Suppress yfinance / urllib noise; show only our own INFO logs
logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s %(name)s: %(message)s",
)
logging.getLogger("src.alert_level1").setLevel(logging.INFO)

SCAN_DATES = [
    "2026-04-17",
    "2026-04-21",
    "2026-04-22",
    "2026-04-23",
    "2026-04-24",
]

TARGET_MIN = 3
TARGET_MAX = 8

# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("PHASE 1 VALIDATION RUN")
print(f"Universe : {len(TEST_UNIVERSE)} stocks")
print(f"Dates    : {SCAN_DATES[0]}  →  {SCAN_DATES[-1]}")
print(f"RSI gaps : 15min ≥ {RSI_GAP_MIN_15MIN} pts  |  1H ≥ {RSI_GAP_MIN_1H} pts")
print("=" * 60)

results: dict[str, list[dict]] = {}

for scan_date in SCAN_DATES:
    print(f"\n── {scan_date} " + "─" * 40)
    # Pass full universe as both lists → every stock scanned for BOTH directions
    alerts = fetch_and_scan(TEST_UNIVERSE, TEST_UNIVERSE, scan_date=scan_date)
    results[scan_date] = alerts

    if not alerts:
        print("  (no alerts)")
    for a in alerts:
        print(
            f"  {a['stock']:15s}  {a['direction']:7s}  {a['timeframe']:5s}"
            f"  rsi_gap={a['rsi_gap']:.1f}  vol_declining={a['volume_declining']}"
        )

# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"{'Date':<12} {'Total':>5}  {'Bull':>4}  {'Bear':>4}  {'15min':>5}  {'1H':>4}")
print("-" * 45)

total_alerts = 0
for d, alerts in results.items():
    bull  = sum(1 for a in alerts if a["direction"] == "BULLISH")
    bear  = sum(1 for a in alerts if a["direction"] == "BEARISH")
    m15   = sum(1 for a in alerts if a["timeframe"] == "15min")
    h1    = sum(1 for a in alerts if a["timeframe"] == "1H")
    flag  = "  ◄ HIGH" if len(alerts) > TARGET_MAX else ("  ◄ LOW" if len(alerts) < TARGET_MIN else "")
    print(f"{d:<12} {len(alerts):>5}  {bull:>4}  {bear:>4}  {m15:>5}  {h1:>4}{flag}")
    total_alerts += len(alerts)

avg = total_alerts / len(SCAN_DATES)
print(f"\nAverage  {avg:.1f} alerts/day  (target {TARGET_MIN}–{TARGET_MAX})")

# ---------------------------------------------------------------------------
# Calibration recommendation
# ---------------------------------------------------------------------------
if avg > TARGET_MAX:
    rec_15 = RSI_GAP_MIN_15MIN + 2
    rec_1h = RSI_GAP_MIN_1H + 2
    action = f"INCREASE — set RSI_GAP_MIN_15MIN={rec_15}, RSI_GAP_MIN_1H={rec_1h}"
elif avg < TARGET_MIN:
    rec_15 = RSI_GAP_MIN_15MIN - 1
    rec_1h = RSI_GAP_MIN_1H - 1
    action = f"DECREASE — set RSI_GAP_MIN_15MIN={rec_15}, RSI_GAP_MIN_1H={rec_1h}"
else:
    rec_15, rec_1h = RSI_GAP_MIN_15MIN, RSI_GAP_MIN_1H
    action = "NO CHANGE — thresholds within target range"

print(f"Threshold action: {action}")

# ---------------------------------------------------------------------------
# Write CALIBRATION_LOG.md entry
# ---------------------------------------------------------------------------
log_path = Path("CALIBRATION_LOG.md")
today = date.today().isoformat()

entry_lines = [
    f"\n## {today} — Phase 1 validation run\n",
    f"| Date | Alerts | Bullish | Bearish | 15min | 1H |\n",
    f"|------|--------|---------|---------|-------|----|\n",
]
for d, alerts in results.items():
    bull = sum(1 for a in alerts if a["direction"] == "BULLISH")
    bear = sum(1 for a in alerts if a["direction"] == "BEARISH")
    m15  = sum(1 for a in alerts if a["timeframe"] == "15min")
    h1   = sum(1 for a in alerts if a["timeframe"] == "1H")
    entry_lines.append(f"| {d} | {len(alerts)} | {bull} | {bear} | {m15} | {h1} |\n")

entry_lines += [
    f"\n**Average**: {avg:.1f} alerts/day (target {TARGET_MIN}–{TARGET_MAX})\n",
    f"\n**RSI gaps at time of run**: 15min ≥ {RSI_GAP_MIN_15MIN} pts, 1H ≥ {RSI_GAP_MIN_1H} pts\n",
    f"\n**Action**: {action}\n",
]

if rec_15 != RSI_GAP_MIN_15MIN or rec_1h != RSI_GAP_MIN_1H:
    entry_lines.append(
        f"\nUpdate `config.py`: `RSI_GAP_MIN_15MIN = {rec_15}`, "
        f"`RSI_GAP_MIN_1H = {rec_1h}`\n"
    )

if not log_path.exists():
    log_path.write_text(
        "# Calibration Log\n\n"
        "Records all RSI gap threshold adjustments with supporting data.\n"
        "Universe: 15 NSE F&O stocks. Target: 3–8 Level 1 alerts per trading day.\n"
    )

with log_path.open("a") as f:
    f.writelines(entry_lines)

print(f"\nResults written to {log_path}")
print("=" * 60)
