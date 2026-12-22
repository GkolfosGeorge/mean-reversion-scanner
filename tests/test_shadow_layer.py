"""Shadow layer (Phase 2): definitions, non-fatal fetching, scan log. All offline."""

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from experiments import shadow_monitor
from experiments.shadow import collect, insider, mail, news_tags, options_defs, scan_log

ASOF = date(2024, 6, 28)


def _chain(strikes, ivs, oi, vol):
    return pd.DataFrame({"strike": strikes, "impliedVolatility": ivs, "bid": 1.0, "ask": 1.1,
                         "openInterest": oi, "volume": vol})


def test_options_features():
    calls = _chain([95, 100, 105], [0.32, 0.30, 0.26], [10, 20, 10], [5, 5, 10])
    puts = _chain([95, 100, 105], [0.36, 0.34, 0.33], [30, 20, 10], [10, 20, 10])
    f = options_defs.features_from_chain(calls, puts, spot=100.0, days=9, rv=0.20)
    assert f["atm_iv"] == pytest.approx(0.32)
    assert f["implied_move"] == pytest.approx(0.32 * np.sqrt(9 / 365))
    assert f["skew"] == pytest.approx(0.36 - 0.26)
    assert f["pcr_oi"] == pytest.approx(1.5) and f["pcr_volume"] == pytest.approx(2.0)
    assert f["iv_minus_rv"] == pytest.approx(0.12)


def test_options_dead_quotes_and_missing_strikes_are_nan():
    calls = _chain([100, 130], [0.00001, 0.4], [0, 0], [0, 0])
    puts = _chain([100], [0.00001], [1], [1])
    f = options_defs.features_from_chain(calls, puts, spot=100.0, days=7)
    assert all(np.isnan(f[k]) for k in ("atm_iv", "skew", "iv_call5", "pcr_oi"))


def test_options_unquoted_contracts_give_no_iv():
    calls = _chain([100, 105], [0.015635, 0.03125], [5, 5], [1, 1]).assign(bid=0.0, ask=0.0)
    f = options_defs.features_from_chain(calls, calls, spot=100.0, days=9)
    assert np.isnan(f["atm_iv"]) and np.isnan(f["skew"]) and f["pcr_oi"] == 1.0


def test_pick_expiry_is_first_at_least_seven_days_out():
    exps = ["2024-07-12", "2024-07-03", "2024-07-05"]
    assert options_defs.pick_expiry(exps, ASOF) == ("2024-07-05", 7)
    assert options_defs.pick_expiry(["2024-07-01"], ASOF) is None


def _tx(filing_date, who, code="P", value=30_000, officer=True, acc=None, idx=0):
    return {"ticker": "X", "accession_number": acc or f"{who}-{filing_date}", "filing_date": filing_date,
            "insider": who, "is_officer": officer, "is_director": False, "transaction_code": code,
            "shares": value / 10, "price_per_share": 10.0, "transaction_index": idx}


def test_cluster_buy_needs_two_officers_and_50k():
    f = insider.features(pd.DataFrame([_tx("2024-06-01", "a"), _tx("2024-06-02", "b"),
                                       _tx("2024-06-03", "c", "S", 1_000)]), ASOF)
    assert f == {"n_buys": 2, "n_buyers": 2, "buy_value": 60_000, "sell_value": 1_000, "cluster_buy": True}
    one = pd.DataFrame([_tx("2024-06-01", "a", value=90_000)])
    assert not insider.features(one, ASOF)["cluster_buy"]
    owners = pd.DataFrame([_tx("2024-06-01", "a", officer=False), _tx("2024-06-02", "b", officer=False)])
    assert not insider.features(owners, ASOF)["cluster_buy"]


def test_joint_filing_value_counted_once():
    tx = pd.DataFrame([_tx("2024-06-01", "a", acc="z"), _tx("2024-06-01", "b", acc="z")])
    f = insider.features(tx, ASOF)
    assert f["buy_value"] == 30_000 and f["n_buyers"] == 2 and not f["cluster_buy"]


def test_insider_window_excludes_scan_day_and_older_than_90_days():
    old = (ASOF - timedelta(days=91)).isoformat()
    tx = pd.DataFrame([_tx(ASOF.isoformat(), "a"), _tx(old, "b"), _tx("2024-07-10", "c")])
    assert insider.features(tx, ASOF)["n_buys"] == 0


@pytest.mark.parametrize("headline,tag", [
    ("Acme Q3 earnings beat estimates", "earnings"),
    ("Acme lowers its annual outlook", "guidance"),
    ("Analyst downgrades Acme, cuts price target", "analyst_action"),
    ("Acme faces FTC antitrust lawsuit", "legal_regulatory"),
    ("Acme to buy Widget Co", "m_and_a"),
    ("Acme CFO to step down", "management_change"),
    ("Acme CFO steps down", "management_change"),
    ("Acme unveils new chip", "product_ops"),
    ("Fed rate cut hopes lift shares", "macro_sector"),
    ("Three things to know today", "other"),
])
def test_news_tags(headline, tag):
    assert tag in news_tags.tag_headline(headline)


def test_recent_headlines_window_and_dedup():
    now = datetime(2024, 6, 28, 21)
    rows = [{"finnhub_id": i, "headline": "h", "published_at": now - timedelta(days=d)}
            for i, d in ((1, 1), (1, 1), (2, 8), (3, -1))]
    assert [r["finnhub_id"] for r in collect.recent_headlines(rows, now)] == [1]


def test_every_source_failing_is_non_fatal_and_leaks_nothing(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("https://api?token=SECRET")

    monkeypatch.delenv("FINNHUB_API_KEY", raising=False)
    monkeypatch.setattr(options_defs, "fetch_options", boom)
    monkeypatch.setattr(insider, "fetch_insider", boom)
    rows, headlines = collect.collect(["X"], {"X": pd.Series([1.0])}, ASOF, tmp_path)
    r = rows["X"]
    assert r["shadow_errors"] == "options:RuntimeError;news:no_api_key;insider:RuntimeError"
    assert np.isnan(r["shadow_opt_atm_iv"]) and np.isnan(r["shadow_news_n"]) and headlines == {}
    assert "N/A" in "\n".join(mail.section(["X"], rows, headlines))
    assert mail.context_fields(r)["shadow_ins_n_buys"] is None


def test_insider_budget_exhausted_gives_no_partial_count(tmp_path):
    with pytest.raises(TimeoutError):
        insider.fetch_insider("X", ASOF, insider.load_cache(tmp_path), [], deadline=0)


def _ohlcv(seed, n=300):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(-0.001, 0.01, n)))
    return pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99,
                         "Close": close, "Volume": 1e6},
                        index=pd.bdate_range(end=ASOF, periods=n))


def test_scan_log_first_write_wins_and_monitor_reads_it(tmp_path):
    data = pd.concat({f"T{i}": _ohlcv(i) for i in range(8)}, axis=1)
    scored = scan_log.top_of_scan(data, top_n=5)
    assert 0 < len(scored) <= 5
    shadow = {s["ticker"]: {**collect._empty_row(), "shadow_errors": "news:no_api_key"} for s in scored}
    table = scan_log.build_table(scored, {}, {}, shadow)
    needed = {"timestamp", "ticker", "composite_score", "s_rsi", "s_mr", "close", "atr",
              "tier", "sector", "config_hash", "shadow_errors", "shadow_opt_schema"}
    assert needed <= set(table.columns)
    path = scan_log.write_scan(table, "2024-06-28", tmp_path)
    assert path.name == "2024-06-28_close.csv.gz"
    assert scan_log.write_scan(table, "2024-06-28", tmp_path) is None
    text = shadow_monitor.render("2024-06", shadow_monitor.load_month("2024-06", tmp_path))
    assert "news:no_api_key" in text
