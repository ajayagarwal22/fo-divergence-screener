#!/usr/bin/env python3
"""
F&O Divergence Screener — Desktop App

Double-click to run. No terminal needed.

Layout:
  - Header: app name + live status dot
  - Buttons: Start | Stop | Open Dashboard
  - Log area: scrollable live feed
  - Auth dialog: pops up on first run of the day
"""

import logging
import queue
import sys
import threading
import time
import webbrowser
from datetime import datetime
from pathlib import Path

import pytz
import customtkinter as ctk

# ---------------------------------------------------------------------------
# Appearance
# ---------------------------------------------------------------------------

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

IST        = pytz.timezone("Asia/Kolkata")
PAUSE_FLAG = Path("PAUSE.flag")


# ---------------------------------------------------------------------------
# Log handler — puts formatted records into a queue for the UI to drain
# ---------------------------------------------------------------------------

class _QueueHandler(logging.Handler):
    def __init__(self, q: queue.Queue):
        super().__init__()
        self.q = q

    def emit(self, record):
        try:
            self.q.put_nowait(self.format(record))
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Auth dialog
# ---------------------------------------------------------------------------

class AuthDialog(ctk.CTkToplevel):
    """
    Modal dialog that walks through the Kite OAuth flow:
      1. Shows the login URL with Open + Copy buttons
      2. Accepts the request_token
      3. Calls authenticate_kite() and stores the result
    """

    def __init__(self, parent, login_url: str):
        super().__init__(parent)
        self.title("Kite Authentication")
        self.geometry("560x340")
        self.resizable(False, False)
        self.grab_set()                    # modal
        self.lift()
        self.focus_force()

        self.kite     = None               # set on success
        self._url     = login_url
        self._result  = None

        pad = {"padx": 24, "pady": 0}

        # Step 1 label
        ctk.CTkLabel(self, text="Step 1 — Open this URL and log in with your Zerodha account:",
                     font=ctk.CTkFont(size=13), anchor="w").pack(fill="x", padx=24, pady=(20, 6))

        # URL box
        url_frame = ctk.CTkFrame(self, fg_color="#1a1a2e", corner_radius=6)
        url_frame.pack(fill="x", padx=24, pady=(0, 8))
        ctk.CTkLabel(url_frame, text=login_url, font=ctk.CTkFont(size=11),
                     text_color="#7ec8e3", wraplength=480, anchor="w",
                     justify="left").pack(padx=12, pady=8)

        # URL buttons
        btn_row = ctk.CTkFrame(self, fg_color="transparent")
        btn_row.pack(fill="x", padx=24, pady=(0, 16))
        ctk.CTkButton(btn_row, text="Open in Browser", width=160,
                      command=self._open_browser).pack(side="left", padx=(0, 8))
        ctk.CTkButton(btn_row, text="Copy URL", width=100, fg_color="#444",
                      hover_color="#555",
                      command=self._copy_url).pack(side="left")

        # Step 2 label
        ctk.CTkLabel(self,
                     text="Step 2 — After login, copy the request_token from the redirect URL and paste below:",
                     font=ctk.CTkFont(size=13), anchor="w",
                     wraplength=510).pack(fill="x", padx=24, pady=(0, 6))

        # Token entry
        self._token_entry = ctk.CTkEntry(self, placeholder_text="Paste request_token here",
                                         height=38, font=ctk.CTkFont(size=13))
        self._token_entry.pack(fill="x", padx=24, pady=(0, 8))
        self._token_entry.bind("<Return>", lambda e: self._authenticate())

        # Status label
        self._status_lbl = ctk.CTkLabel(self, text="", font=ctk.CTkFont(size=12),
                                         text_color="#e06c75")
        self._status_lbl.pack(padx=24, pady=(0, 4))

        # Bottom buttons
        bottom = ctk.CTkFrame(self, fg_color="transparent")
        bottom.pack(fill="x", padx=24, pady=(0, 16))
        ctk.CTkButton(bottom, text="Authenticate", width=140,
                      command=self._authenticate).pack(side="left")
        ctk.CTkButton(bottom, text="Cancel", width=90, fg_color="#444",
                      hover_color="#555",
                      command=self.destroy).pack(side="right")

    def _open_browser(self):
        webbrowser.open(self._url)

    def _copy_url(self):
        self.clipboard_clear()
        self.clipboard_append(self._url)

    def _authenticate(self):
        token = self._token_entry.get().strip()
        if not token:
            self._status_lbl.configure(text="Please paste a request_token first.")
            return

        self._status_lbl.configure(text="Authenticating …", text_color="#e5c07b")
        self.update()

        from src.kite_data import authenticate_kite
        kite = authenticate_kite(token)
        if kite:
            self.kite = kite
            self._status_lbl.configure(text="Authenticated!", text_color="#98c379")
            self.after(600, self.destroy)
        else:
            self._status_lbl.configure(
                text="Authentication failed — check token and try again.",
                text_color="#e06c75",
            )


# ---------------------------------------------------------------------------
# Main app window
# ---------------------------------------------------------------------------

class App(ctk.CTk):

    def __init__(self):
        super().__init__()
        self.title("F&O Divergence Screener")
        self.geometry("780x560")
        self.minsize(620, 420)

        Path("logs").mkdir(exist_ok=True)
        Path("state").mkdir(exist_ok=True)

        # Internal state
        self._running          = False
        self._log_queue: queue.Queue = queue.Queue()
        self._screener_thread: threading.Thread | None = None
        self._dashboard_thread: threading.Thread | None = None
        self._live_session     = None

        # Wire all loggers to our queue handler
        fmt     = logging.Formatter("%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
                                     datefmt="%H:%M:%S")
        q_hand  = _QueueHandler(self._log_queue)
        q_hand.setFormatter(fmt)

        file_hand = logging.FileHandler("logs/screener.log")
        file_hand.setFormatter(fmt)

        root_logger = logging.getLogger()
        root_logger.setLevel(logging.INFO)
        root_logger.addHandler(q_hand)
        root_logger.addHandler(file_hand)

        self._build_ui()
        self._poll_logs()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        self.grid_rowconfigure(2, weight=1)
        self.grid_columnconfigure(0, weight=1)

        # ── Header ────────────────────────────────────────────────────
        header = ctk.CTkFrame(self, height=56, corner_radius=0, fg_color="#141428")
        header.grid(row=0, column=0, sticky="ew")
        header.grid_propagate(False)
        header.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(header, text="F&O Divergence Screener",
                     font=ctk.CTkFont(size=16, weight="bold")).grid(
            row=0, column=0, padx=20, pady=14, sticky="w")

        self._status_dot = ctk.CTkLabel(header, text="● STOPPED",
                                         font=ctk.CTkFont(size=12, weight="bold"),
                                         text_color="#e06c75")
        self._status_dot.grid(row=0, column=2, padx=20, sticky="e")

        # ── Button bar ────────────────────────────────────────────────
        bar = ctk.CTkFrame(self, height=52, corner_radius=0, fg_color="#1e1e32")
        bar.grid(row=1, column=0, sticky="ew")
        bar.grid_propagate(False)

        self._start_btn = ctk.CTkButton(bar, text="▶  Start", width=120,
                                         fg_color="#1a73e8", hover_color="#1558b0",
                                         font=ctk.CTkFont(size=13, weight="bold"),
                                         command=self._on_start)
        self._start_btn.pack(side="left", padx=(16, 8), pady=10)

        self._stop_btn = ctk.CTkButton(bar, text="■  Stop", width=100,
                                        fg_color="#444", hover_color="#333",
                                        font=ctk.CTkFont(size=13),
                                        state="disabled",
                                        command=self._on_stop)
        self._stop_btn.pack(side="left", padx=(0, 8), pady=10)

        ctk.CTkButton(bar, text="⬡  Open Dashboard", width=160,
                      fg_color="#1e8e3e", hover_color="#156830",
                      font=ctk.CTkFont(size=13),
                      command=self._open_dashboard).pack(side="left", pady=10)

        self._pause_btn = ctk.CTkButton(bar, text="⏸  Pause", width=100,
                                         fg_color="#6c6c6c", hover_color="#555",
                                         font=ctk.CTkFont(size=13),
                                         command=self._toggle_pause)
        self._pause_btn.pack(side="left", padx=8, pady=10)

        ctk.CTkButton(bar, text="Clear Log", width=90,
                      fg_color="#333", hover_color="#444",
                      font=ctk.CTkFont(size=12),
                      command=self._clear_log).pack(side="right", padx=16, pady=10)

        # ── Log area ──────────────────────────────────────────────────
        log_frame = ctk.CTkFrame(self, corner_radius=0, fg_color="#0d0d1a")
        log_frame.grid(row=2, column=0, sticky="nsew")
        log_frame.grid_rowconfigure(0, weight=1)
        log_frame.grid_columnconfigure(0, weight=1)

        self._log_box = ctk.CTkTextbox(log_frame, font=ctk.CTkFont(family="Menlo", size=12),
                                        fg_color="#0d0d1a", text_color="#abb2bf",
                                        corner_radius=0, wrap="word",
                                        state="disabled")
        self._log_box.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)

        # ── Footer ────────────────────────────────────────────────────
        footer = ctk.CTkFrame(self, height=24, corner_radius=0, fg_color="#141428")
        footer.grid(row=3, column=0, sticky="ew")
        footer.grid_propagate(False)
        self._footer_lbl = ctk.CTkLabel(footer, text="Ready",
                                         font=ctk.CTkFont(size=11),
                                         text_color="#666")
        self._footer_lbl.pack(side="left", padx=14)

    # ------------------------------------------------------------------
    # Button callbacks
    # ------------------------------------------------------------------

    def _on_start(self):
        from src.kite_data import get_kite_client, get_login_url

        kite = get_kite_client()

        if kite is None:
            url = get_login_url()
            if not url:
                self._log("ERROR: KITE_API_KEY not set in .env")
                return
            dialog = AuthDialog(self, url)
            self.wait_window(dialog)
            kite = dialog.kite
            if kite is None:
                self._log("Authentication cancelled or failed.")
                return

        self._running = True
        self._set_status(running=True)

        # Start Flask dashboard in background daemon thread
        if self._dashboard_thread is None or not self._dashboard_thread.is_alive():
            self._dashboard_thread = threading.Thread(
                target=self._run_dashboard, daemon=True, name="dashboard"
            )
            self._dashboard_thread.start()
            self._log("Dashboard started at http://localhost:5050")

        # Start screener loop in background thread
        self._screener_thread = threading.Thread(
            target=self._screener_loop, args=(kite,), daemon=True, name="screener"
        )
        self._screener_thread.start()

    def _on_stop(self):
        self._running = False
        self._set_status(running=False)
        self._log("Stop requested — flushing remaining candles …")

    def _open_dashboard(self):
        webbrowser.open("http://localhost:5050")

    def _toggle_pause(self):
        if PAUSE_FLAG.exists():
            PAUSE_FLAG.unlink()
            self._pause_btn.configure(text="⏸  Pause")
            self._log("Resumed")
        else:
            PAUSE_FLAG.touch()
            self._pause_btn.configure(text="▶  Resume")
            self._log("Paused — delete PAUSE.flag or click Resume to continue")

    def _clear_log(self):
        self._log_box.configure(state="normal")
        self._log_box.delete("1.0", "end")
        self._log_box.configure(state="disabled")

    # ------------------------------------------------------------------
    # Background threads
    # ------------------------------------------------------------------

    def _screener_loop(self, kite):
        from config import TEST_UNIVERSE, MARKET_CLOSE
        from src.kite_live import LiveSession

        session = LiveSession(kite, TEST_UNIVERSE)
        if not session.startup():
            self.after(0, lambda: self._set_status(running=False))
            return

        self._live_session = session

        h_close, m_close = map(int, MARKET_CLOSE.split(":"))

        while self._running:
            now = datetime.now(tz=IST)
            if now.hour > h_close or (now.hour == h_close and now.minute >= m_close):
                break
            if PAUSE_FLAG.exists():
                time.sleep(30)
                continue
            session.process_candle_events()
            time.sleep(1)

        session.stop()
        self._live_session = None
        self.after(0, lambda: self._set_status(running=False))

    def _run_dashboard(self):
        try:
            from werkzeug.serving import make_server
            from src.dashboard import app as flask_app
            server = make_server("0.0.0.0", 5050, flask_app)
            server.serve_forever()
        except Exception as exc:
            logging.getLogger(__name__).error("Dashboard failed to start: %s", exc)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _set_status(self, running: bool):
        if running:
            self._status_dot.configure(text="● LIVE", text_color="#98c379")
            self._start_btn.configure(state="disabled")
            self._stop_btn.configure(state="normal")
            self._footer_lbl.configure(text="Screener is running")
        else:
            self._running = False
            self._status_dot.configure(text="● STOPPED", text_color="#e06c75")
            self._start_btn.configure(state="normal")
            self._stop_btn.configure(state="disabled")
            if PAUSE_FLAG.exists():
                PAUSE_FLAG.unlink()
            self._pause_btn.configure(text="⏸  Pause")
            self._footer_lbl.configure(text="Ready")

    def _log(self, msg: str):
        ts = datetime.now(tz=IST).strftime("%H:%M:%S")
        line = f"{ts}  {msg}\n"
        self._log_box.configure(state="normal")
        self._log_box.insert("end", line)
        self._log_box.see("end")
        self._log_box.configure(state="disabled")

    def _poll_logs(self):
        """Drain the log queue and append to the text box. Called every 200 ms."""
        try:
            while True:
                line = self._log_queue.get_nowait()
                self._log_box.configure(state="normal")
                self._log_box.insert("end", line + "\n")
                self._log_box.see("end")
                self._log_box.configure(state="disabled")
        except queue.Empty:
            pass
        self.after(200, self._poll_logs)

    def _on_close(self):
        self._running = False
        if PAUSE_FLAG.exists():
            PAUSE_FLAG.unlink()
        self.destroy()


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app = App()
    app.mainloop()
