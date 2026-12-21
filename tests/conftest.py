import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def snapshot():
    """(data, membership) from the frozen snapshot of the golden run."""
    from experiments.common import load_snapshot

    return load_snapshot()


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """
    run_backtest() downloads SPY only for the summary's benchmark_return; no
    trade depends on it. Block it so the tests are offline and deterministic.
    """
    import backtester

    monkeypatch.setattr(backtester.yf, "download", lambda *a, **k: pd.DataFrame())
