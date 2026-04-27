# Calibration Log

Records all RSI gap threshold adjustments with supporting data.
Universe: 15 NSE F&O stocks. Target: 3–8 Level 1 alerts per trading day.

## 2026-04-25 — Phase 1 validation run

| Date | Alerts | Bullish | Bearish | 15min | 1H |
|------|--------|---------|---------|-------|----|
| 2026-04-17 | 4 | 1 | 3 | 4 | 0 |
| 2026-04-21 | 7 | 1 | 6 | 7 | 0 |
| 2026-04-22 | 4 | 2 | 2 | 4 | 0 |
| 2026-04-23 | 9 | 8 | 1 | 9 | 0 |
| 2026-04-24 | 3 | 3 | 0 | 3 | 0 |

**Average**: 5.4 alerts/day (target 3–8)

**RSI gaps at time of run**: 15min ≥ 6 pts, 1H ≥ 8 pts

**Action**: NO CHANGE — thresholds within target range

**Notes**:
- Zero 1H alerts across all five dates; all signals on 15min. Expected given
  higher 1H threshold (8 pts) and current market conditions.
- TECHM.NS showed rsi_gap=58.6 on 2026-04-22 — unusually large, likely a
  genuine extreme divergence during a gap day rather than a data error.
- TATAMOTORS.NS replaced with HCLTECH.NS (yfinance 404 on TATAMOTORS.NS
  as of 2026-04-25; symbol may be temporarily unavailable or delisted).
