# Known Limitations

## yfinance (Phase 1)

### No reliable 4H OHLCV data
yfinance does not provide 4H candles for NSE stocks. Workaround: resample 1H OHLCV to 4H.

### Resampling must never cross day boundaries
yfinance 1H data spans multiple days. A naive `resample('4H')` will create phantom overnight candles
by merging the last candle of one day with the first candle of the next. Fix: use
`groupby(date)` on the DatetimeIndex and resample each day independently.

### Timezone issues on intraday data
yfinance may return timestamps in UTC or in a timezone-naive format.
All timestamps must be converted to Asia/Kolkata (IST) immediately on ingestion.
Before converting, check `df.index.tzinfo` — if the index is already in IST, skip conversion.
Double-converting shifts all candles by +5:30, silently corrupting every intraday calculation.

### Incomplete intraday data
yfinance occasionally returns partial or empty DataFrames for NSE intraday requests,
especially for less-liquid stocks or after corporate actions. On any validation failure
(row count, NaN threshold, non-monotonic timestamps), the stock is skipped and logged.
The system never crashes on bad data.

### VWAP at 09:15 is NaN (yfinance returns zero volume for the opening candle)
yfinance does not include NSE pre-open auction trades in the 09:15 candle; it reports
Volume = 0 for that bar. TradingView receives auction volume from the exchange feed and
therefore shows a valid VWAP at 09:15. In this system, VWAP at 09:15 will be NaN and
the first valid VWAP value will be at 09:20 (once real trading volume accumulates).
This does not affect divergence or entry-trigger logic, which only uses VWAP from 09:30
onwards. In Phase 2 (Kite Connect), live tick volume will be available from the first
trade and this limitation will disappear.

### RSI warm-up period
The first `period - 1` candles of any RSI series will be NaN while Wilder's smoothing
initialises. Do not use RSI values from this warm-up window in divergence detection.

## General

### Stateless design
No database. All state is held in memory and checkpointed to `state/alerts_YYYYMMDD.json`.
On restart, today's file is reloaded to avoid duplicate alert storms, but any in-flight
candle-level state (e.g. partial expiry counts) is reset.

### Phase 1 swing detection uses look-ahead
`confirmed=True` swing detection requires 3 candles to the right of the pivot.
This is acceptable for historical backtesting but must never be used in Phase 2 live mode.
Live mode always uses `confirmed=False` (left side only, marked `provisional=True`).
