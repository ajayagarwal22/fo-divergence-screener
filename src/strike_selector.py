"""Strike price recommendation for F&O entries."""
import calendar
from datetime import date

STRIKE_INTERVALS: dict[str, int] = {
    "RELIANCE.NS":   50,
    "HDFCBANK.NS":   50,
    "INFY.NS":       25,
    "TCS.NS":       100,
    "ICICIBANK.NS":  25,
    "AXISBANK.NS":   25,
    "BAJFINANCE.NS": 100,
    "LT.NS":         50,
    "SBIN.NS":       10,
    "WIPRO.NS":      10,
    "HCLTECH.NS":    25,
    "MARUTI.NS":    100,
    "ADANIPORTS.NS": 25,
    "SUNPHARMA.NS":  25,
    "TECHM.NS":      25,
}
_DEFAULT_INTERVAL = 50


def _last_thursday(year: int, month: int) -> date:
    last_day = calendar.monthrange(year, month)[1]
    for day in range(last_day, 0, -1):
        if date(year, month, day).weekday() == 3:
            return date(year, month, day)
    raise ValueError(f"No Thursday in {year}-{month}")


def nearest_monthly_expiry(today: date | None = None) -> str:
    """Return nearest NSE monthly expiry (last Thursday of month) as 'DD MMM YYYY'."""
    ref = today or date.today()
    year, month = ref.year, ref.month
    expiry = _last_thursday(year, month)
    if expiry <= ref:
        month += 1
        if month > 12:
            month, year = 1, year + 1
        expiry = _last_thursday(year, month)
    return expiry.strftime("%d %b %Y")


def recommend_strike(price: float, ticker: str, direction: str) -> dict:
    """
    Return ATM and slightly ITM strike for a given entry price and direction.

    BULLISH → CE: ATM = nearest strike, ITM = one strike below ATM
    BEARISH → PE: ATM = nearest strike, ITM = one strike above ATM
    """
    interval = STRIKE_INTERVALS.get(ticker, _DEFAULT_INTERVAL)
    atm = round(price / interval) * interval
    option_type = "CE" if direction == "BULLISH" else "PE"
    itm = atm - interval if direction == "BULLISH" else atm + interval

    return {
        "option_type": option_type,
        "atm_strike":  atm,
        "itm_strike":  itm,
        "expiry":      nearest_monthly_expiry(),
    }
