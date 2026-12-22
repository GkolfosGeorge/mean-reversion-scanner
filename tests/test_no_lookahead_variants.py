"""Future poisoning (see test_no_lookahead.py) for the two Phase 1 exit variants."""
import pandas as pd
import pytest

import backtester
from config_locked import assert_single_change, baseline_kwargs
from tests.test_no_lookahead import _decisions, _poison, _subset

VARIANTS = [("A_no_breakeven", {"atr_trail_mult": 3.5}), ("B_time_exit", {"time_exit_days": 20})]


def _run(data, membership, cutoff, variant, extra):
    kw = baseline_kwargs(data, membership)
    kw["start_date"] = (cutoff - pd.DateOffset(months=12)).strftime("%Y-%m-%d")
    kw["end_date"] = (cutoff + pd.DateOffset(months=3)).strftime("%Y-%m-%d")
    kw["exit_variant"] = variant
    kw.update(extra)
    assert_single_change(kw, allowed={"start_date", "end_date", "exit_variant",
                                      "time_exit_days", "atr_trail_mult"})
    return backtester.run_backtest(**kw)


@pytest.mark.slow
@pytest.mark.parametrize("cutoff", ["2015-06-30", "2020-03-31"])
@pytest.mark.parametrize("variant,extra", VARIANTS)
def test_future_poisoning_variants(snapshot, cutoff, variant, extra):
    data, membership = snapshot
    T = pd.Timestamp(cutoff)
    clean = _subset(data, membership, T)
    dirty = _poison(clean, T)
    a = _decisions(_run(clean, membership, T, variant, extra), T)
    b = _decisions(_run(dirty, membership, T, variant, extra), T)
    assert len(a[0]) > 0 and len(a[1]) > 0
    for x, y in zip(a, b):
        pd.testing.assert_frame_equal(x, y, check_exact=True)
