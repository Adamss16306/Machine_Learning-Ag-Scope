"""Read-only XAG/USD practice candles. No user-controlled URL or trading API."""

import os
import re

import pandas as pd
import requests
import streamlit as st

from src.feature_engineering import build_features

ENDPOINT = "https://api-fxpractice.oanda.com/v3/accounts/{account}/instruments/XAG_USD/candles"
ONLINE = "Online XAG/USD · OANDA Practice"
BAR = pd.Timedelta(hours=4)


class MarketError(ValueError):
    """Safe to display without sending request headers to the browser."""


def _setting(name):
    value = os.environ.get(name)
    if not value:
        try:
            value = st.secrets.get(name)
        except FileNotFoundError:
            value = None
    return value.strip() if isinstance(value, str) else ""


def credentials():
    account = _setting("OANDA_PRACTICE_ACCOUNT_ID")
    token = _setting("OANDA_PRACTICE_TOKEN")
    if not re.fullmatch(r"[0-9]+(?:-[0-9]+)+", account) or not token:
        raise MarketError("Online updates need a practice account ID and API token in the host's "
                          "Streamlit secrets. See README → Online market data. You can still use Upload CSV.")
    return account, token


def parse_candles(payload, now):
    """Validate the whole snapshot before replacing the session's last good data."""
    if not isinstance(payload, dict) or payload.get("instrument") != "XAG_USD" or payload.get("granularity") != "H4":
        raise MarketError("The provider did not return XAG/USD four-hour data.")
    candles = payload.get("candles")
    if not isinstance(candles, list):
        raise MarketError("The provider returned an invalid candle list.")
    rows = []
    try:
        for candle in candles:
            if not isinstance(candle, dict) or type(candle.get("complete")) is not bool:
                raise ValueError
            if not candle["complete"]:
                continue
            start = pd.Timestamp(candle["time"]).tz_convert("UTC")
            if start.floor("4h") != start:
                raise ValueError
            if start + BAR > now:
                continue
            bid = candle["bid"]
            volume = candle["volume"]
            if type(volume) is not int or volume < 0:
                raise ValueError
            rows.append((start, *(float(bid[k]) for k in "ohlc"), volume))
        bars = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        if len(bars) < 37:
            raise MarketError("The provider returned fewer than 37 completed four-hour bars.")
        features = build_features(bars)
    except MarketError:
        raise
    except (TypeError, ValueError, OverflowError, KeyError):
        raise MarketError("The provider returned invalid or inconsistent price data.") from None
    return bars, features


@st.cache_data(ttl=60, max_entries=2, show_spinner=False)
def fetch_market():
    """Share a short-lived market snapshot, never the host's token."""
    account, token = credentials()
    try:
        response = requests.get(
            ENDPOINT.format(account=account),
            headers={"Authorization": f"Bearer {token}", "Accept-Datetime-Format": "RFC3339"},
            params={"price": "B", "granularity": "H4", "count": 1000, "dailyAlignment": 0,
                    "alignmentTimezone": "UTC", "smooth": "false"},
            timeout=(4, 10), allow_redirects=False,
        )
        if response.status_code in (401, 403):
            raise MarketError("OANDA denied access. Check the host's practice token and XAG/USD access.")
        if response.status_code == 429:
            raise MarketError("OANDA has limited requests. Please wait before updating again.")
        if response.status_code != 200:
            raise MarketError(f"Market update failed (HTTP {response.status_code}).")
        payload = response.json()
    except MarketError:
        raise
    except (requests.RequestException, ValueError, UnicodeError):
        raise MarketError("Could not read OANDA market data. Try again later.") from None
    checked = pd.Timestamp.now(tz="UTC")
    bars, features = parse_candles(payload, checked)
    return bars, features, checked


def market_panel(simple=False):
    st.caption("Online prices use completed 4-hour periods and may be delayed." if simple else
               "OANDA Practice · XAG/USD bid · completed 4-hour bars only. Updates may be cached for 60 seconds.")
    if st.button("Update market data", icon=":material/refresh:", type="primary"):
        try:
            with st.spinner("Checking for completed XAG/USD bars…"):
                result = fetch_market()
            previous = st.session_state.get("market_snapshot")
            if previous is not None and result[1].decision_time.iloc[-1] < previous[1].decision_time.iloc[-1]:
                raise MarketError("The provider returned older data than the last successful update.")
            st.session_state.market_snapshot = result
            st.session_state.pop("market_error", None)
            st.session_state.pop("silver_close", None)
        except MarketError as exc:
            st.session_state.market_error = str(exc)
    error = st.session_state.get("market_error")
    if error:
        st.warning(error)
    snapshot = st.session_state.get("market_snapshot")
    if snapshot is None:
        if not error:
            st.info("Click Update market data to get the latest available prices." if simple else
                    "Click Update market data to load the latest completed candles.")
        return None
    bars, features, checked = snapshot
    if error:
        st.warning("Update failed. Showing the last successful snapshot in this session.")
    if simple:
        st.caption(f"Prices last checked: {checked:%d %b %Y %H:%M UTC}. "
                   "The online source differs from the training source, so past accuracy may not apply.")
    else:
        st.caption(f"Last successful fetch · {checked:%d %b %Y %H:%M UTC}. "
                   "OANDA counts price updates as volume. The models were trained on another feed, "
                   "so the published test scores may not transfer.")
    return bars, features
