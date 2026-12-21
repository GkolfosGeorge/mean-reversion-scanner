"""
Future poisoning: replace everything after a cutoff T with noise. No decision
dated <= T (score, entry, exit) may change.

Δηλητηριάζουμε το μέλλον: αν κάποια απόφαση πριν το T αλλάξει, η στρατηγική
«είδε» δεδομένα που δεν είχε.
"""

import numpy as np
import pandas as pd
import pytest

import backtester
from config_locked import assert_single_change, baseline_kwargs
from experiments.asof import asof_join

CUTOFFS = ["2015-06-30", "2020-03-31", "2023-09-29"]
N_TICKERS = 80
PRICE_FIELDS = ["Open", "High", "Low", "Close", "Adj Close"]


def _subset(data, membership, cutoff: pd.Timestamp) -> pd.DataFrame:
    """80 members at T (seeded sample), full history."""
    members = membership[
        (membership["date_added"] <= cutoff)
        & (membership["date_removed"].isna() | (membership["date_removed"] >= cutoff))
    ]["ticker"]
    have = set(data.columns.get_level_values(0))
    pool = sorted(
        t for t in set(members) & have
        if data[t]["Close"].loc[cutoff - pd.DateOffset(months=30):cutoff].count() > 500
    )
    picked = sorted(np.random.default_rng(0).choice(pool, N_TICKERS, replace=False))
    return data.loc[:, data.columns.get_level_values(0).isin(picked)]


def _poison(data: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """After T: every bar x random factor 0.5-1.5, volume shuffled."""
    rng = np.random.default_rng(123)
    out = data.copy()
    future = out.index > cutoff
    n = int(future.sum())
    assert n > 0
    for t in out.columns.get_level_values(0).unique():
        factor = rng.uniform(0.5, 1.5, size=n)     # one per bar keeps OHLC consistent
        for field in PRICE_FIELDS:
            if (t, field) in out.columns:
                out.loc[future, (t, field)] = out.loc[future, (t, field)].to_numpy() * factor
        out.loc[future, (t, "Volume")] = rng.permutation(out.loc[future, (t, "Volume")].to_numpy())
    return out


def _run(data, membership, cutoff: pd.Timestamp) -> dict:
    kw = baseline_kwargs(data, membership)
    kw["start_date"] = (cutoff - pd.DateOffset(months=12)).strftime("%Y-%m-%d")
    kw["end_date"] = (cutoff + pd.DateOffset(months=3)).strftime("%Y-%m-%d")
    assert_single_change(kw, allowed={"start_date", "end_date"})
    return backtester.run_backtest(**kw)


def _decisions(result: dict, cutoff: pd.Timestamp):
    """Everything that was decided on or before T."""
    t = result["trades"]
    entries = (t[pd.to_datetime(t["entry_date"]) <= cutoff]
               [["ticker", "entry_date", "entry_price", "shares", "signal_score"]]
               .sort_values(["entry_date", "ticker"]).reset_index(drop=True))
    exits = (t[pd.to_datetime(t["exit_date"]) <= cutoff]
             [["ticker", "entry_date", "exit_date", "exit_price", "exit_reason", "pnl"]]
             .sort_values(["exit_date", "ticker"]).reset_index(drop=True))
    equity = result["equity"]
    equity = equity[equity.index <= cutoff]
    return entries, exits, equity


def _scores(data: pd.DataFrame, cutoff: pd.Timestamp, weights: dict) -> dict:
    return {
        t: backtester._compute_mr_score_at_date(data[t].dropna(), cutoff, weights=weights)
        for t in data.columns.get_level_values(0).unique()
    }


@pytest.mark.slow
@pytest.mark.parametrize("cutoff", CUTOFFS)
def test_future_poisoning(snapshot, cutoff):
    data, membership = snapshot
    T = pd.Timestamp(cutoff)
    clean = _subset(data, membership, T)
    dirty = _poison(clean, T)

    weights = baseline_kwargs(None, None)["scorer_weights"]
    assert _scores(clean, T, weights) == _scores(dirty, T, weights)

    res_clean, res_dirty = _run(clean, membership, T), _run(dirty, membership, T)
    a, b = _decisions(res_clean, T), _decisions(res_dirty, T)
    assert len(a[0]) > 0 and len(a[1]) > 0, "vacuous test: nothing was decided before T"
    for x, y in zip(a, b):
        pd.testing.assert_frame_equal(x, y, check_exact=True)

    # The poison must be strong enough to change something after T.
    assert not res_clean["equity"].equals(res_dirty["equity"])


@pytest.mark.slow
def test_poisoning_detects_a_leak(snapshot):
    """Negative control: poison from 3 months BEFORE T and the check must fail."""
    data, membership = snapshot
    T = pd.Timestamp(CUTOFFS[1])
    clean = _subset(data, membership, T)
    dirty = _poison(clean, T - pd.DateOffset(months=3))
    a = _decisions(_run(clean, membership, T), T)
    b = _decisions(_run(dirty, membership, T), T)
    assert not all(x.equals(y) for x, y in zip(a, b))


def test_asof_join_is_strictly_before():
    features = pd.DataFrame({
        "ticker": ["A", "A", "A", "B"],
        "available_at": pd.to_datetime(["2020-01-01", "2020-01-10", "2020-01-20", "2020-01-05"]),
        "value": [1, 2, 3, 9],
    })
    decisions = pd.DataFrame(
        {"ticker": ["A", "B", "A", "A"],
         "decision_timestamp": pd.to_datetime(["2020-01-10", "2020-01-04", "2020-02-01", "2019-12-31"])},
        index=[7, 3, 5, 1],
    )
    out = asof_join(features, decisions)
    assert list(out.index) == [7, 3, 5, 1]
    assert out.loc[7, "value"] == 1              # same timestamp is NOT visible
    assert pd.isna(out.loc[3, "value"])          # B's row is published later
    assert out.loc[5, "value"] == 3
    assert pd.isna(out.loc[1, "value"])


def test_asof_join_requires_available_at():
    decisions = pd.DataFrame({"ticker": ["A"], "decision_timestamp": pd.to_datetime(["2020-01-01"])})
    with pytest.raises(ValueError, match="available_at"):
        asof_join(pd.DataFrame({"ticker": ["A"], "value": [1]}), decisions)
