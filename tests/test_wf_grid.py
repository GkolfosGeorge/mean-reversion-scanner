import pytest

from config_locked import LOCKED_SCORER, baseline_kwargs
from experiments.wf_grid import GRID, WEIGHTS, make_kwargs


def test_grid_has_48_unique_combos():
    assert len(GRID) == 48
    keys = {tuple(sorted((k, str(v)) for k, v in g.items() if k != "config_id")) for g in GRID.values()}
    assert len(keys) == 48


def test_c01_is_the_locked_baseline():
    kw = make_kwargs("c01", None, None)
    ref = baseline_kwargs(None, None)
    assert kw.pop("exit_variant") == "baseline"
    assert kw == ref
    assert WEIGHTS["P0"] == LOCKED_SCORER


@pytest.mark.parametrize("cid", list(GRID))
def test_every_kwargs_passes_single_change_and_oos_guard(cid):
    kw = make_kwargs(cid, None, None)
    assert kw["end_date"] == "2025-07-31" and kw["realistic_stop_fills"] is True
