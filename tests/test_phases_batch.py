"""Phases 3.0, 4a, 5a, 6 on synthetic data (offline)."""

import time
from datetime import date

import pandas as pd
import pytest

from experiments import data_quality, insider_coverage, news_archive_tags, options_features
from experiments.shadow import collect


def chain(day="2027-01-04", spot=100.0):
    rows = []
    for expiry in ("2027-01-15", "2027-02-05"):
        for kind in ("call", "put"):
            for strike, iv in ((95.0, 0.35), (100.0, 0.30), (105.0, 0.27)):
                rows.append({"ticker": "AAA", "expiration": expiry, "option_type": kind,
                             "strike": strike, "bid": 2.0, "ask": 2.2, "volume": 10.0,
                             "open_interest": 100.0 if kind == "call" else 150.0,
                             "implied_volatility": iv, "underlying_price": spot,
                             "snapshot_date": pd.Timestamp(day)})
    return pd.DataFrame(rows)


def test_options_features_of_one_snapshot():
    f = options_features.ticker_features(chain(), date(2027, 1, 4), None)
    assert f["expiry"] == "2027-01-15" and f["v2_expiry"] == "2027-02-05"
    assert f["atm_iv"] == pytest.approx(0.30) and f["put_skew"] == pytest.approx(0.05)
    assert f["pcr_oi"] == pytest.approx(1.5)


def test_options_available_only_after_the_snapshot_day(tmp_path):
    chain().to_parquet(tmp_path / "options_2027-01-04.parquet")
    table = options_features.build(tmp_path, tmp_path / "no_prices.parquet")
    row = table.iloc[0]
    assert row["available_at"] == pd.Timestamp("2027-01-04 23:59:59")
    assert options_features.coverage(table)["days"] == 1


def test_news_window_excludes_the_pick_day_and_older_than_7_days():
    stamps = ["2027-01-02 23:00", "2027-01-03 00:00", "2027-01-09 22:00", "2027-01-10 09:00"]
    news = pd.DataFrame({"ticker": "AAA", "headline": "Analyst upgrades AAA",
                         "published_at": pd.to_datetime(stamps)})
    counts = news_archive_tags.window_counts(news, "AAA", "2027-01-10")
    assert counts["news_n"] == 2 and counts["analyst_action"] == 2


def test_insider_coverage_uses_only_earlier_filings():
    filings = {"AAA": pd.DatetimeIndex(["2020-05-01"])}
    covered = insider_coverage.covered
    assert covered(filings, "AAA", pd.Timestamp("2020-05-02"))
    assert not covered(filings, "AAA", pd.Timestamp("2020-05-01"))      # same day
    assert not covered(filings, "AAA", pd.Timestamp("2021-06-01"))      # older than 365 days
    assert not covered(filings, "BBB", pd.Timestamp("2020-05-02"))


def test_data_quality_flags_gap_zero_volume_and_jump():
    calendar = pd.bdate_range("2027-01-04", periods=20)
    keep = calendar.delete(range(5, 12))                                # 7 days missing
    df = pd.DataFrame({"Close": 10.0, "Volume": 100.0}, index=keep)
    df.iloc[2, df.columns.get_loc("Volume")] = 0
    df.iloc[-1, df.columns.get_loc("Close")] = 20.0
    r = data_quality.check_ticker(df, calendar)
    assert r["gaps"] == [(str(calendar[12].date()), 7)] and r["zero_volume"] == 1
    assert r["jumps"] == [(str(calendar[-1].date()), 1.0)]


def test_retry_once_on_connection_error(monkeypatch):
    monkeypatch.setattr(collect, "RETRY_SLEEP_S", 0)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError("fetch")
        return "ok"

    assert collect._retry_once(flaky, time.time() + 60) == "ok" and len(calls) == 2
    calls.clear()
    with pytest.raises(ConnectionError):
        collect._retry_once(flaky, time.time() - 1)                     # no time left
    assert len(calls) == 1
