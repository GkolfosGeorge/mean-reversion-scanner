import pytest

from config_locked import OOS_START, assert_single_change, baseline_kwargs


def _kw():
    return baseline_kwargs(data=None, membership=None)


def test_locked_values():
    kw = _kw()
    assert kw["signal_threshold"] == 6.0
    assert kw["target_atr_mult"] == 6.0
    assert kw["realistic_stop_fills"] is True
    assert kw["end_date"] < OOS_START


def test_baseline_passes():
    assert_single_change(_kw(), allowed=set())


def test_allowed_change_passes():
    kw = _kw()
    kw["target_atr_mult"] = 8.0
    assert_single_change(kw, allowed={"target_atr_mult"})


@pytest.mark.parametrize("key,value", [
    ("signal_threshold", 6.5),
    ("target_atr_mult", 4.0),
    ("realistic_stop_fills", False),
    ("unknown_kwarg", 1),
])
def test_drift_raises(key, value):
    kw = _kw()
    kw[key] = value
    with pytest.raises(AssertionError, match="CONFIG DRIFT"):
        assert_single_change(kw, allowed=set())


def test_scorer_weight_drift_raises():
    kw = _kw()
    kw["scorer_weights"]["w_mr"] = 0.30
    with pytest.raises(AssertionError, match="CONFIG DRIFT"):
        assert_single_change(kw, allowed=set())


@pytest.mark.parametrize("end_date", [OOS_START, "2026-01-01", None])
def test_oos_end_date_raises(end_date):
    kw = _kw()
    kw["end_date"] = end_date
    with pytest.raises(AssertionError, match="OOS GUARD"):
        assert_single_change(kw, allowed={"end_date"})


def test_copies_are_independent():
    a = _kw()
    a["scorer_weights"]["w_rsi"] = 0.99
    assert _kw()["scorer_weights"]["w_rsi"] == 0.30
