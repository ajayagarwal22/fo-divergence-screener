"""
Unit tests for the Kite Connect data layer.

All KiteConnect API calls are mocked — no live credentials required.
Tests verify that fetch functions return DataFrames in the same format
as their yfinance equivalents (correct columns, IST DatetimeIndex).
"""

import sys
import json
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import pandas as pd
import pytest
import pytz

sys.path.insert(0, ".")
import src.kite_data as kd
from src.kite_data import (
    _clean_symbol,
    _to_dataframe,
    authenticate_kite,
    fetch_15min_kite,
    fetch_1h_kite,
    fetch_5min_kite,
    fetch_daily_kite,
    get_instrument_token,
    get_kite_client,
    load_session,
    save_session,
)

IST = pytz.timezone("Asia/Kolkata")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _kite_records(n: int = 5, interval_minutes: int = 15) -> list[dict]:
    """Synthetic kite.historical_data() output."""
    base = datetime(2024, 1, 15, 9, 15, tzinfo=IST)
    return [
        {
            "date":   pd.Timestamp(base) + pd.Timedelta(minutes=interval_minutes * i),
            "open":   100.0 + i,
            "high":   102.0 + i,
            "low":    98.0  + i,
            "close":  101.0 + i,
            "volume": 10000 + i * 100,
        }
        for i in range(n)
    ]


def _mock_kite(records=None, token=256265):
    """Return a MagicMock mimicking an authenticated KiteConnect instance."""
    kite = MagicMock()
    kite.access_token = "fake_access_token"
    kite.historical_data.return_value = records if records is not None else _kite_records()
    kite.instruments.return_value = [
        {"tradingsymbol": "RELIANCE", "instrument_token": token, "segment": "NSE"},
        {"tradingsymbol": "HDFCBANK", "instrument_token": token + 1, "segment": "NSE"},
    ]
    return kite


# ---------------------------------------------------------------------------
# _clean_symbol
# ---------------------------------------------------------------------------

class TestCleanSymbol:
    def test_strips_ns_suffix(self):
        assert _clean_symbol("RELIANCE.NS") == "RELIANCE"

    def test_strips_bo_suffix(self):
        assert _clean_symbol("RELIANCE.BO") == "RELIANCE"

    def test_already_clean(self):
        assert _clean_symbol("RELIANCE") == "RELIANCE"

    def test_lowercased_input(self):
        assert _clean_symbol("reliance.ns") == "RELIANCE"


# ---------------------------------------------------------------------------
# _to_dataframe
# ---------------------------------------------------------------------------

class TestToDataframe:
    def test_columns_match_yfinance(self):
        df = _to_dataframe(_kite_records())
        assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]

    def test_index_is_datetime(self):
        df = _to_dataframe(_kite_records())
        assert isinstance(df.index, pd.DatetimeIndex)

    def test_index_is_ist(self):
        df = _to_dataframe(_kite_records())
        assert "Kolkata" in str(df.index.tzinfo) or "IST" in str(df.index.tzinfo)

    def test_index_is_sorted(self):
        records = _kite_records(5)
        records_rev = list(reversed(records))
        df = _to_dataframe(records_rev)
        assert df.index.is_monotonic_increasing

    def test_empty_records_returns_empty_df(self):
        df = _to_dataframe([])
        assert df.empty
        assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]

    def test_row_count_matches(self):
        df = _to_dataframe(_kite_records(7))
        assert len(df) == 7

    def test_values_preserved(self):
        records = _kite_records(1)
        df = _to_dataframe(records)
        assert df["Open"].iloc[0] == records[0]["open"]
        assert df["Close"].iloc[0] == records[0]["close"]
        assert df["Volume"].iloc[0] == records[0]["volume"]

    def test_naive_datetime_localised_to_ist(self):
        # Kite sometimes returns naive datetimes (IST without tz info)
        records = [{"date": datetime(2024, 1, 15, 9, 15),  # naive
                    "open": 100.0, "high": 102.0, "low": 98.0,
                    "close": 101.0, "volume": 5000}]
        df = _to_dataframe(records)
        assert df.index[0].tzinfo is not None


# ---------------------------------------------------------------------------
# Session persistence
# ---------------------------------------------------------------------------

class TestSession:
    def test_save_and_load_same_day(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.kite_data._SESSION_FILE", tmp_path / "sess.json")
        monkeypatch.setattr("src.kite_data._STATE_DIR",   tmp_path)
        save_session("tok123")
        assert load_session() == "tok123"

    def test_stale_session_returns_none(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.kite_data._SESSION_FILE", tmp_path / "sess.json")
        data = {"access_token": "old_tok", "date": "2020-01-01"}
        (tmp_path / "sess.json").write_text(json.dumps(data))
        assert load_session() is None

    def test_missing_file_returns_none(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.kite_data._SESSION_FILE", tmp_path / "missing.json")
        assert load_session() is None

    def test_corrupt_file_returns_none(self, tmp_path, monkeypatch):
        f = tmp_path / "sess.json"
        f.write_text("NOT JSON {{")
        monkeypatch.setattr("src.kite_data._SESSION_FILE", f)
        assert load_session() is None


# ---------------------------------------------------------------------------
# get_kite_client
# ---------------------------------------------------------------------------

class TestGetKiteClient:
    def test_returns_none_when_no_api_key(self, monkeypatch):
        monkeypatch.delenv("KITE_API_KEY", raising=False)
        assert get_kite_client() is None

    def test_returns_none_when_no_session(self, monkeypatch):
        monkeypatch.setenv("KITE_API_KEY", "testkey")
        with patch("src.kite_data.load_session", return_value=None):
            assert get_kite_client() is None

    def test_returns_client_with_valid_session(self, monkeypatch):
        monkeypatch.setenv("KITE_API_KEY", "testkey")
        with patch("src.kite_data.load_session", return_value="valid_tok"):
            with patch("src.kite_data.KiteConnect") as MockKite:
                client = get_kite_client()
                MockKite.assert_called_once_with(api_key="testkey")
                MockKite.return_value.set_access_token.assert_called_once_with("valid_tok")


# ---------------------------------------------------------------------------
# authenticate_kite
# ---------------------------------------------------------------------------

class TestAuthenticateKite:
    def test_returns_none_when_credentials_missing(self, monkeypatch):
        monkeypatch.delenv("KITE_API_KEY",    raising=False)
        monkeypatch.delenv("KITE_API_SECRET", raising=False)
        assert authenticate_kite("req_tok") is None

    def test_saves_session_on_success(self, monkeypatch, tmp_path):
        monkeypatch.setenv("KITE_API_KEY",    "key")
        monkeypatch.setenv("KITE_API_SECRET", "secret")
        monkeypatch.setattr("src.kite_data._SESSION_FILE", tmp_path / "sess.json")
        monkeypatch.setattr("src.kite_data._STATE_DIR",   tmp_path)
        with patch("src.kite_data.KiteConnect") as MockKite:
            MockKite.return_value.generate_session.return_value = {"access_token": "acc_tok"}
            result = authenticate_kite("req_tok")
            assert result is not None
            assert load_session() == "acc_tok"

    def test_returns_none_on_api_error(self, monkeypatch):
        monkeypatch.setenv("KITE_API_KEY",    "key")
        monkeypatch.setenv("KITE_API_SECRET", "secret")
        with patch("src.kite_data.KiteConnect") as MockKite:
            MockKite.return_value.generate_session.side_effect = Exception("auth failed")
            assert authenticate_kite("bad_tok") is None


# ---------------------------------------------------------------------------
# get_instrument_token
# ---------------------------------------------------------------------------

class TestGetInstrumentToken:
    def setup_method(self):
        kd._instrument_cache.clear()

    def test_returns_token_for_known_symbol(self):
        kite = _mock_kite(token=256265)
        tok = get_instrument_token(kite, "RELIANCE.NS")
        assert tok == 256265

    def test_strips_ns_suffix(self):
        kite = _mock_kite(token=341249)
        # HDFCBANK is the second entry in the mock, so token = token+1
        tok = get_instrument_token(kite, "HDFCBANK.NS")
        assert tok == 341250

    def test_returns_none_for_unknown_symbol(self):
        kite = _mock_kite()
        tok = get_instrument_token(kite, "UNKNOWN.NS")
        assert tok is None

    def test_caches_result(self):
        kite = _mock_kite()
        get_instrument_token(kite, "RELIANCE.NS")
        get_instrument_token(kite, "RELIANCE.NS")
        kite.instruments.assert_called_once()  # second call hits cache

    def test_returns_none_on_api_exception(self):
        kite = MagicMock()
        kite.instruments.side_effect = Exception("network error")
        tok = get_instrument_token(kite, "RELIANCE.NS")
        assert tok is None


# ---------------------------------------------------------------------------
# fetch_daily_kite
# ---------------------------------------------------------------------------

class TestFetchDailyKite:
    def setup_method(self):
        kd._instrument_cache.clear()

    def test_returns_dataframe(self):
        kite = _mock_kite(records=_kite_records(n=200, interval_minutes=1440))
        with patch("src.kite_data.get_kite_client", return_value=kite):
            df = fetch_daily_kite("RELIANCE.NS", kite=kite)
        assert df is not None
        assert isinstance(df, pd.DataFrame)

    def test_correct_columns(self):
        kite = _mock_kite(records=_kite_records(5, 1440))
        df = fetch_daily_kite("RELIANCE.NS", kite=kite)
        assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]

    def test_returns_none_for_empty_response(self):
        kite = _mock_kite(records=[])
        df = fetch_daily_kite("RELIANCE.NS", kite=kite)
        assert df is None

    def test_returns_none_when_no_kite_client(self):
        with patch("src.kite_data.get_kite_client", return_value=None):
            df = fetch_daily_kite("RELIANCE.NS")
        assert df is None

    def test_uses_day_interval(self):
        kite = _mock_kite(records=_kite_records(5, 1440))
        fetch_daily_kite("RELIANCE.NS", kite=kite)
        assert "day" in str(kite.historical_data.call_args)

    def test_returns_none_on_api_exception(self):
        kite = _mock_kite()
        kite.historical_data.side_effect = Exception("API error")
        df = fetch_daily_kite("RELIANCE.NS", kite=kite)
        assert df is None


# ---------------------------------------------------------------------------
# fetch_15min_kite
# ---------------------------------------------------------------------------

class TestFetch15minKite:
    def setup_method(self):
        kd._instrument_cache.clear()

    def test_returns_dataframe(self):
        kite = _mock_kite(records=_kite_records(50, 15))
        df = fetch_15min_kite("RELIANCE.NS", kite=kite)
        assert df is not None

    def test_correct_columns(self):
        kite = _mock_kite(records=_kite_records(50, 15))
        df = fetch_15min_kite("RELIANCE.NS", kite=kite)
        assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume"]

    def test_uses_15minute_interval(self):
        kite = _mock_kite(records=_kite_records(5, 15))
        fetch_15min_kite("RELIANCE.NS", kite=kite)
        assert "15minute" in str(kite.historical_data.call_args)

    def test_returns_none_on_empty(self):
        kite = _mock_kite(records=[])
        assert fetch_15min_kite("RELIANCE.NS", kite=kite) is None

    def test_returns_none_on_exception(self):
        kite = _mock_kite()
        kite.historical_data.side_effect = Exception("timeout")
        assert fetch_15min_kite("RELIANCE.NS", kite=kite) is None


# ---------------------------------------------------------------------------
# fetch_5min_kite
# ---------------------------------------------------------------------------

class TestFetch5minKite:
    def setup_method(self):
        kd._instrument_cache.clear()

    def test_returns_dataframe(self):
        kite = _mock_kite(records=_kite_records(50, 5))
        df = fetch_5min_kite("RELIANCE.NS", kite=kite)
        assert df is not None

    def test_uses_5minute_interval(self):
        kite = _mock_kite(records=_kite_records(5, 5))
        fetch_5min_kite("RELIANCE.NS", kite=kite)
        assert "5minute" in str(kite.historical_data.call_args)

    def test_index_is_ist(self):
        kite = _mock_kite(records=_kite_records(5, 5))
        df = fetch_5min_kite("RELIANCE.NS", kite=kite)
        assert "Kolkata" in str(df.index.tzinfo) or "IST" in str(df.index.tzinfo)


# ---------------------------------------------------------------------------
# fetch_1h_kite
# ---------------------------------------------------------------------------

class TestFetch1hKite:
    def setup_method(self):
        kd._instrument_cache.clear()

    def test_returns_dataframe(self):
        kite = _mock_kite(records=_kite_records(50, 60))
        df = fetch_1h_kite("RELIANCE.NS", kite=kite)
        assert df is not None

    def test_uses_60minute_interval(self):
        kite = _mock_kite(records=_kite_records(5, 60))
        fetch_1h_kite("RELIANCE.NS", kite=kite)
        assert "60minute" in str(kite.historical_data.call_args)

    def test_returns_none_on_empty(self):
        kite = _mock_kite(records=[])
        assert fetch_1h_kite("RELIANCE.NS", kite=kite) is None
