"""
Regression of the 2026-12-23 close run (GitHub Actions, no local caches): all 60
rows had "options:no expiry; options_v2:no expiry; news_relevant:no name".
Offline: yfinance, Wikipedia and Finnhub are faked.
"""

from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from experiments.shadow import collect, insider, news_relevance, options_defs

ASOF = date(2026, 12, 23)
CLOSES = pd.Series(np.linspace(95, 100, 40), index=pd.bdate_range("2026-10-29", periods=40))
WIKI = """<table><tr><th>Symbol</th><th>Security</th></tr>
<tr><td>AAA</td><td>Acme Widgets Inc. (Class A)</td></tr></table>"""


def _chain():
    side = pd.DataFrame({"strike": [95.0, 100.0, 105.0], "bid": 2.0, "ask": 2.2,
                         "openInterest": 10, "volume": 5, "impliedVolatility": 0.3})
    return type("Chain", (), {"calls": side, "puts": side.copy()})()


class RefusedTicker:
    """Yahoo refuses crumb-authenticated calls while the process holds a bad crumb."""

    def __init__(self, symbol):
        self.symbol = symbol

    @staticmethod
    def _refused():
        from yfinance.data import YfData
        return YfData()._crumb == "BAD"

    @property
    def options(self):
        return () if self._refused() else (str(ASOF + timedelta(days=9)), str(ASOF + timedelta(days=30)))

    def option_chain(self, expiry):
        return _chain()

    @property
    def info(self):
        return {}           # no name, refused or not


class FakeScanner:
    sleep = 0

    def __init__(self, *a, **k):
        pass

    def _fetch_ticker(self, ticker):
        now = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=1)
        return [{"finnhub_id": 1, "headline": "Acme Widgets beats estimates", "published_at": now},
                {"finnhub_id": 2, "headline": "Markets close mixed", "published_at": now}]


@pytest.fixture
def actions_env(monkeypatch, tmp_path):
    """No caches: no names on disk, yfinance session already refused by Yahoo."""
    import news_scanner
    import ticker_provider
    import yfinance as yf
    from yfinance.data import YfData

    monkeypatch.setattr(news_relevance, "_sp500", None)     # no names from an earlier test
    monkeypatch.setattr(options_defs, "_resets_failed", 0)
    data = YfData()
    saved = (data._session, data._crumb, data._cookie)
    data._crumb = "BAD"
    monkeypatch.setattr(yf, "Ticker", RefusedTicker)
    monkeypatch.setattr(news_scanner, "NewsScanner", FakeScanner)
    monkeypatch.setattr(ticker_provider, "_download_with_retry",
                        lambda *a, **k: type("R", (), {"text": WIKI})())
    monkeypatch.setattr(insider, "fetch_insider", lambda *a, **k: insider.empty())
    monkeypatch.setattr("time.sleep", lambda s: None)
    monkeypatch.setattr("yfinance.cache.get_cookie_cache",
                        lambda: type("C", (), {"store": lambda self, *a: None})())
    monkeypatch.setattr(data, "get", lambda *a, **k: type("R", (), {"status_code": 401})())
    yield tmp_path
    data._session, data._crumb, data._cookie = saved


def _run(tmp_path):
    rows, _ = collect.collect(["AAA"], {"AAA": CLOSES}, ASOF, tmp_path, save=False)
    return rows["AAA"]


def test_options_recover_from_a_refused_yahoo_session(actions_env):
    row = _run(actions_env)
    assert row["shadow_opt_expiry"] == "2027-01-01"
    assert row["shadow_opt_v2_expiry"] == "2027-01-22"
    assert "options" not in row["shadow_errors"]


def test_company_name_without_local_cache_or_yahoo(actions_env):
    row = _run(actions_env)
    assert row["shadow_news_relevant_n"] == 1
    assert "news_relevant" not in row["shadow_errors"]


def test_refused_for_good_records_http_status(actions_env, monkeypatch):
    monkeypatch.setattr(RefusedTicker, "_refused", staticmethod(lambda: True))
    row = _run(actions_env)
    assert "options:no expiry http401" in row["shadow_errors"]
    assert "options_v2:no expiry http401" in row["shadow_errors"]
