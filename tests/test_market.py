"""Simulate OANDA without credentials or internet access."""
from unittest.mock import Mock

import pandas as pd
import pytest
import requests
from streamlit.testing.v1 import AppTest

from dashboard import ROOT
from dashboard import market
from dashboard.data_loader import clean_bars
from dashboard.ui import target_date


def response_data():
    stamps = pd.date_range("2026-12-01", periods=70, freq="4h", tz="UTC")
    return {"instrument": "XAG_USD", "granularity": "H4", "candles": [
        {"time": t.isoformat(), "complete": True, "volume": 321 + i,
         "bid": {"o": "43.2", "h": "44", "l": "42.3", "c": str(43 + (i % 5) / 10)}}
        for i, t in enumerate(stamps)]}


def test_only_completed_bars_and_calendar_targets():
    payload = response_data()
    payload["candles"][-3]["complete"] = False
    now = pd.Timestamp("2026-12-12 08:01Z")
    bars, features = market.parse_candles(payload, now)
    assert len(bars) == 67
    assert len(features) == len(bars) - 36
    assert features.decision_time.iloc[-1] == pd.Timestamp("2026-12-12 04:00Z")
    start = pd.Timestamp("2026-12-18 20:00Z")
    assert [target_date(start, h) for h in (1, 7, 30)] == [
        "19 Dec 2026 · 20:00 UTC", "25 Dec 2026 · 20:00 UTC", "17 Jan 2027 · 20:00 UTC"]


@pytest.mark.parametrize("problem", ["asset", "interval", "too_short", "duplicate", "invalid", "unaligned"])
def test_invalid_feeds_rejected(problem):
    data = response_data()
    rows = data["candles"]
    if problem == "asset":
        data["instrument"] = "XAU_USD"
    elif problem == "interval":
        data["granularity"] = "H1"
    elif problem == "too_short":
        del rows[36:]
    elif problem == "duplicate":
        rows.append(rows[-1])
    elif problem == "invalid":
        rows[3]["bid"]["h"] = "0"
    else:
        rows[3]["time"] = "2026-12-01T12:30:00Z"
    with pytest.raises(market.MarketError):
        market.parse_candles(data, pd.Timestamp("2026-12-19T00:00Z"))


def test_upload_cutoff_preserves_study_dates():
    from io import StringIO
    t = pd.Timestamp("2027-03-11T12:00Z")
    ms = t.value // 10**6
    csv = f"timestamp,open,high,low,close,volume\n{ms},10,11,9,10,1\n{ms+14400000},10,11,9,10,1"
    assert len(clean_bars(StringIO(csv), end_exclusive=t + pd.Timedelta(milliseconds=1))) == 1
    with pytest.raises(ValueError):
        clean_bars(StringIO(csv))


def test_request_and_credentials(monkeypatch):
    market.fetch_market.clear()
    monkeypatch.setattr(market, "credentials", lambda: ("001-001-1234567-001", "mock"))
    request = Mock(return_value=Mock(status_code=200, json=lambda: response_data()))
    monkeypatch.setattr(market.requests, "get", request)
    try:
        bars, features, _ = market.fetch_market()
        assert len(bars) == 70
        assert len(features) == 34
        assert request.call_args.args == ("https://api-fxpractice.oanda.com/v3/accounts/001-001-1234567-001/instruments/XAG_USD/candles",)
        kwargs = request.call_args.kwargs
        assert kwargs["params"]["price"] == "B" and kwargs["params"]["granularity"] == "H4"
        assert kwargs["params"]["dailyAlignment"] == 0
        assert kwargs["allow_redirects"] is False
        market.fetch_market.clear()
        for error in [requests.Timeout("secret"), Mock(status_code=401), Mock(status_code=429)]:
            request.side_effect = [error]
            with pytest.raises(market.MarketError) as e:
                market.fetch_market()
            assert "secret" not in str(e.value)
    finally:
        market.fetch_market.clear()


def test_online_update_and_failure_keep_last_snapshot(monkeypatch):
    now = pd.Timestamp("2026-12-20T00:00Z")
    snapshot = (*market.parse_candles(response_data(), now), now)
    fetch = Mock(side_effect=[market.MarketError("Token missing"), snapshot,
                              market.MarketError("Network unavailable")])
    monkeypatch.setattr(market, "fetch_market", fetch)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    app.sidebar.radio[0].set_value("Research and tools").run()
    app.sidebar.radio[1].set_value("Time-series mode").run()
    next(x for x in app.selectbox if x.label == "Dataset").set_value(market.ONLINE).run()
    assert not fetch.called and not app.dataframe
    app.button[0].click().run()
    assert not app.dataframe and "Token missing" in app.warning[0].value
    app.button[0].click().run()
    assert not app.exception and not app.error
    table = app.dataframe[1].value
    assert table["Days"].tolist() == [1, 7, 30]
    assert table["Target (UTC)"].tolist() == [
        target_date(snapshot[1].decision_time.iloc[-1], h) for h in [1, 7, 30]]
    app.button[0].click().run()
    assert any("last successful snapshot" in w.value for w in app.warning)
    pd.testing.assert_frame_equal(table, app.dataframe[1].value)

def test_no_credentials_no_request(monkeypatch):
    market.fetch_market.clear()
    monkeypatch.setattr(market, "_setting", lambda name: "")
    request = Mock()
    monkeypatch.setattr(market.requests, "get", request)
    with pytest.raises(market.MarketError, match="practice account ID"):
        market.fetch_market()
    request.assert_not_called()
