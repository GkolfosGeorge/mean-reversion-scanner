"""
The locked baseline on the frozen snapshot must reproduce the golden trades
EXACTLY (no tolerance). Any change in behaviour turns this red.
"""

import io

import pandas as pd
import pytest

import backtester
from config_locked import assert_single_change, baseline_kwargs
from experiments.common import GOLDEN_DIR


def _read(buffer_or_path):
    return pd.read_csv(buffer_or_path, float_precision="round_trip")


@pytest.mark.slow
def test_defaults_unchanged(snapshot):
    data, membership = snapshot
    kw = baseline_kwargs(data, membership)
    assert_single_change(kw, allowed=set())
    trades = backtester.run_backtest(**kw)["trades"]

    got = io.StringIO(trades.to_csv(index=False, lineterminator="\n"))
    pd.testing.assert_frame_equal(_read(got), _read(GOLDEN_DIR / "trades.csv"), check_exact=True)
