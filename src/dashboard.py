"""
Web dashboard for the F&O Divergence Screener.

Run:   python src/dashboard.py
Then open http://localhost:5050 in your browser.

Reads state/alerts_YYYYMMDD.json for today's alerts.
Auto-refreshes every 30 seconds. No external CSS/JS dependencies.
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import pytz
from flask import Flask

IST       = pytz.timezone("Asia/Kolkata")
app       = Flask(__name__)
logger    = logging.getLogger(__name__)
_STATE_DIR = Path("state")


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _load_alerts() -> list[dict]:
    date_str   = datetime.now(tz=IST).strftime("%Y%m%d")
    state_file = _STATE_DIR / f"alerts_{date_str}.json"
    if not state_file.exists():
        return []
    try:
        return json.loads(state_file.read_text())
    except Exception:
        return []


# ---------------------------------------------------------------------------
# HTML helpers
# ---------------------------------------------------------------------------

_STATUS_COLOR = {
    "ACTIVE":      "#1a73e8",
    "TRIGGERED":   "#1e8e3e",
    "EXITED":      "#e65c00",
    "EXPIRED":     "#9e9e9e",
    "EXPIRED_EOD": "#9e9e9e",
}


def _badge(text: str, color: str) -> str:
    return (
        f'<span style="background:{color};color:#fff;padding:2px 10px;'
        f'border-radius:12px;font-size:11px;font-weight:600">{text}</span>'
    )


def _status_badge(status: str) -> str:
    color = _STATUS_COLOR.get(status, "#888")
    return _badge(status, color)


def _direction_badge(direction: str) -> str:
    if direction == "BULLISH":
        return '<span style="color:#1e8e3e;font-weight:700">▲ BULLISH</span>'
    if direction == "BEARISH":
        return '<span style="color:#d93025;font-weight:700">▼ BEARISH</span>'
    return direction


def _table(rows: list[dict], mode: str = "active") -> str:
    if not rows:
        return '<p style="color:#aaa;font-style:italic;padding:8px 0">No alerts</p>'

    if mode == "triggered":
        headers = ["Stock", "Direction", "TF", "Entry", "Stop Loss", "Strike (ATM/ITM)", "Expiry", "Signal Time", "Status"]
        keys    = ["stock", "direction", "timeframe", "entry_close", "stop_loss", "_strike", "expiry", "timestamp", "status"]
    elif mode == "exited":
        headers = ["Stock", "Direction", "Entry", "Exit", "Reason", "Time", "Status"]
        keys    = ["stock", "direction", "entry_close", "exit_price", "exit_reason", "exit_timestamp", "status"]
    else:
        headers = ["Stock", "Direction", "Timeframe", "RSI Gap", "Signal Time", "Expiry Count", "Status"]
        keys    = ["stock", "direction", "timeframe", "rsi_gap", "timestamp", "expiry_candle_count", "status"]

    th = "".join(f"<th>{h}</th>" for h in headers)
    rows_html = ""
    for r in rows:
        cells = ""
        for h, k in zip(headers, keys):
            if k == "_strike":
                atm = r.get("atm_strike", "—")
                itm = r.get("itm_strike", "—")
                opt = r.get("option_type", "")
                val = f"{atm} / {itm} {opt}" if atm != "—" else "—"
            else:
                val = r.get(k, "—")
            if h == "Status":
                val = _status_badge(str(val))
            elif h == "Direction":
                val = _direction_badge(str(val))
            elif h == "RSI Gap" and val not in ("—", None):
                val = f"{float(val):.1f}"
            elif val is None:
                val = "—"
            cells += f"<td>{val}</td>"
        rows_html += f"<tr>{cells}</tr>"

    return f"""
    <table>
      <thead><tr>{th}</tr></thead>
      <tbody>{rows_html}</tbody>
    </table>"""


def _section(title: str, rows: list[dict], dot_color: str, mode: str = "active") -> str:
    count = len(rows)
    return f"""
    <div class="card">
      <div class="card-header">
        <span class="dot" style="background:{dot_color}"></span>
        <span class="card-title">{title}</span>
        <span class="pill">{count}</span>
      </div>
      {_table(rows, mode=mode)}
    </div>"""


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    alerts    = _load_alerts()
    now_str   = datetime.now(tz=IST).strftime("%d %b %Y  %H:%M:%S IST")
    date_str  = datetime.now(tz=IST).strftime("%Y%m%d")
    date_disp = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"

    def _sort_key(a):
        return a.get("timestamp", "")

    active    = sorted([a for a in alerts if a.get("status") == "ACTIVE"],    key=_sort_key, reverse=True)
    triggered = sorted([a for a in alerts if a.get("status") == "TRIGGERED"], key=_sort_key, reverse=True)
    exited    = sorted([a for a in alerts if a.get("status") == "EXITED"],    key=_sort_key, reverse=True)
    expired   = sorted([a for a in alerts if a.get("status") in ("EXPIRED", "EXPIRED_EOD")], key=_sort_key, reverse=True)

    total = len(alerts)
    state_path = f"state/alerts_{date_str}.json"

    css = """
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #f0f2f5;
      color: #1a1a2e;
      padding: 28px 32px;
      min-height: 100vh;
    }
    .header { margin-bottom: 28px; }
    .header h1 { font-size: 20px; font-weight: 700; letter-spacing: -0.3px; }
    .meta { font-size: 13px; color: #888; margin-top: 6px; }
    .meta span { margin-right: 20px; }

    .stats { display: flex; gap: 14px; margin-bottom: 24px; flex-wrap: wrap; }
    .stat-box {
      background: #fff;
      border-radius: 10px;
      padding: 14px 20px;
      min-width: 120px;
      box-shadow: 0 1px 3px rgba(0,0,0,.07);
    }
    .stat-box .num { font-size: 28px; font-weight: 700; line-height: 1; }
    .stat-box .lbl { font-size: 11px; color: #888; margin-top: 4px;
                     text-transform: uppercase; letter-spacing: .5px; }

    .card {
      background: #fff;
      border-radius: 10px;
      padding: 20px 24px;
      margin-bottom: 18px;
      box-shadow: 0 1px 3px rgba(0,0,0,.07);
    }
    .card-header {
      display: flex;
      align-items: center;
      gap: 8px;
      margin-bottom: 16px;
    }
    .dot { width: 10px; height: 10px; border-radius: 50%; flex-shrink: 0; }
    .card-title { font-size: 14px; font-weight: 600; flex: 1; }
    .pill {
      background: #f0f0f0;
      color: #555;
      border-radius: 10px;
      font-size: 11px;
      padding: 2px 9px;
      font-weight: 600;
    }

    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th {
      text-align: left;
      padding: 6px 14px;
      border-bottom: 2px solid #f0f0f0;
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: .4px;
      color: #999;
    }
    td { padding: 9px 14px; border-bottom: 1px solid #f7f7f7; vertical-align: middle; }
    tr:last-child td { border-bottom: none; }
    tr:hover td { background: #fafbfc; }

    .footer {
      font-size: 11px;
      color: #bbb;
      text-align: center;
      margin-top: 12px;
    }
    """

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta http-equiv="refresh" content="30">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>F&amp;O Screener</title>
  <style>{css}</style>
</head>
<body>

<div class="header">
  <h1>F&amp;O Divergence Screener</h1>
  <p class="meta">
    <span>&#128197; {date_disp}</span>
    <span>&#128336; {now_str}</span>
    <span>&#128257; auto-refresh 30 s</span>
  </p>
</div>

<div class="stats">
  <div class="stat-box">
    <div class="num" style="color:#1a73e8">{len(active)}</div>
    <div class="lbl">Active</div>
  </div>
  <div class="stat-box">
    <div class="num" style="color:#1e8e3e">{len(triggered)}</div>
    <div class="lbl">Triggered</div>
  </div>
  <div class="stat-box">
    <div class="num" style="color:#e65c00">{len(exited)}</div>
    <div class="lbl">Exited</div>
  </div>
  <div class="stat-box">
    <div class="num" style="color:#9e9e9e">{len(expired)}</div>
    <div class="lbl">Expired</div>
  </div>
  <div class="stat-box">
    <div class="num">{total}</div>
    <div class="lbl">Total today</div>
  </div>
</div>

{_section("Active Alerts",  active,    "#1a73e8")}
{_section("Triggered",      triggered, "#1e8e3e", mode="triggered")}
{_section("Exited",         exited,    "#e65c00", mode="exited")}
{_section("Expired",        expired,   "#9e9e9e")}

<p class="footer">State: {state_path}</p>

</body>
</html>"""

    return page


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from werkzeug.serving import make_server
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5050
    print(f"Dashboard →  http://localhost:{port}")
    make_server("0.0.0.0", port, app).serve_forever()
