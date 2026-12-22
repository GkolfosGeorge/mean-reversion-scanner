"""
Unit tests for the Phase 1 opt-in exit variants (WORK_PLAN 1.1), synthetic data.
Ένα σενάριο ανά exit reason. / One scenario per exit reason.
"""
import pandas as pd
import pytest

import backtester
from backtester import _check_exit_daily

N = 120
IDX = pd.bdate_range("2020-01-01", periods=N)


def make_df(overrides: dict[int, dict] | None = None, base=100.0) -> pd.DataFrame:
    """Flat bars: O=C=100, H=100.2, L=99.8 (i.e. never touches stop 94 / trigger 102)."""
    df = pd.DataFrame({"Open": base, "High": base + 0.2, "Low": base - 0.2, "Close": base}, index=IDX)
    for i, row in (overrides or {}).items():
        for k, v in row.items():
            df.iloc[i, df.columns.get_loc(k)] = v
    return df


def make_pos(target=1000.0, atr=2.0):
    # entry on IDX[0]; hard floor = 100 - 3*2 = 94; trigger = 102
    return {"entry_price": 100.0, "atr_at_entry": atr, "entry_date": IDX[0],
            "peak_price": 100.0, "target_2": target}


def run(df, variant, pos=None, start=1, end=None, **kw):
    pos = pos or make_pos()
    period = df.iloc[start:end]
    return _check_exit_daily(pos, period, max_hold_days=365, exit_variant=variant,
                             full_index=df.index, realistic_stop_fills=True, **kw)


def test_invalid_variant_raises():
    with pytest.raises(ValueError):
        run(make_df(), "nonsense")


def test_baseline_is_default():
    df = make_df({20: {"Low": 98.0}})
    a = _check_exit_daily(make_pos(), df.iloc[1:], 365, realistic_stop_fills=True)
    b = run(df, "baseline")
    assert a == b and a[0] == "stop_breakeven"


def test_A_stop_guard():
    df = make_df({5: {"Low": 90.0, "Open": 99.0}})
    r, px, d = run(df, "A_no_breakeven")
    assert r == "stop_guard" and px == 94.0 and d == IDX[5]


def test_A_no_breakeven_phase_and_stop_floor():
    # Flat after guard: baseline would exit at 100 (breakeven); A keeps the position.
    df = make_df({60: {"Low": 93.0, "Open": 99.0}})
    assert run(df, "baseline")[0] == "stop_breakeven"
    r, px, d = run(df, "A_no_breakeven")
    assert r == "stop_floor" and px == 94.0 and d == IDX[60]


def test_A_trail_without_entry_floor():
    # peak 103 >= trigger 102 -> trail = 103 - 2.5*2 = 98 (< entry), baseline would use 100.
    df = make_df({20: {"High": 103.0}, 30: {"Low": 97.5, "Open": 99.0}})
    r, px, d = run(df, "A_no_breakeven")
    assert r == "stop_trail" and px == 98.0 and d == IDX[30]


def test_A_trail_clamped_by_hard_floor_and_mult():
    # mult 5 -> 103 - 10 = 93 < hard floor 94 -> stop = 94
    df = make_df({20: {"High": 103.0}, 30: {"Low": 93.5, "Open": 99.0}})
    r, px, _ = run(df, "A_no_breakeven", atr_trail_mult=5.0)
    assert r == "stop_trail" and px == 94.0
    # mult 3.5 -> 103 - 7 = 96
    df2 = make_df({20: {"High": 103.0}, 30: {"Low": 95.5, "Open": 99.0}})
    r, px, _ = run(df2, "A_no_breakeven", atr_trail_mult=3.5)
    assert r == "stop_trail" and px == 96.0


def test_A_target_still_active():
    df = make_df({10: {"High": 120.0}})
    r, px, _ = run(df, "A_no_breakeven", pos=make_pos(target=112.0))
    assert r == "target_2" and px == 112.0


def test_B_time_exit_exactly_on_40th_trading_day():
    df = make_df()
    r, px, d = run(df, "B_time_exit", time_exit_days=40)
    assert r == "time_exit" and d == IDX[40] and px == 100.0   # 40th row after entry row 0
    r, px, d = run(df, "B_time_exit", time_exit_days=20)
    assert d == IDX[20]


def test_B_time_exit_across_two_review_periods():
    df = make_df()
    pos = make_pos()
    # period 1: rows 1..22 (review at row 22) -> nothing yet
    r1 = _check_exit_daily(pos, df.iloc[1:23], 365, exit_variant="B_time_exit",
                           time_exit_days=40, full_index=df.index)
    assert r1 == (None, None, None)
    # period 2: rows 23..44 -> exit exactly at row 40, not at row 23 (=1st row of period)
    r2 = _check_exit_daily(pos, df.iloc[23:45], 365, exit_variant="B_time_exit",
                           time_exit_days=40, full_index=df.index)
    assert r2[0] == "time_exit" and r2[2] == IDX[40]


def test_B_no_trailing_and_no_breakeven():
    # Rally to 120 then fall back to 99.5: baseline/A would stop out; B holds until the time exit.
    df = make_df({10: {"High": 120.0}, 15: {"Low": 99.0, "Close": 99.5}})
    assert run(df, "baseline")[0] in ("stop_breakeven", "stop_trail")
    r, _, d = run(df, "B_time_exit", time_exit_days=40)
    assert r == "time_exit" and d == IDX[40]


def test_B_catastrophe_stop_and_gap_fill():
    df = make_df({25: {"Low": 85.0, "Open": 90.0}})
    r, px, d = run(df, "B_time_exit")
    assert r == "stop_floor" and px == 90.0 and d == IDX[25]   # gap through 94 -> Open


def test_B_time_exit_counts_rows_not_calendar_days_with_gaps():
    # Remove 5 rows from the ticker index (holidays/halts): 40 ROWS, not 40 bdays.
    df = make_df().drop(IDX[10:15])
    r, _, d = _check_exit_daily(make_pos(), df.iloc[1:], 365, exit_variant="B_time_exit",
                                time_exit_days=40, full_index=df.index)
    assert r == "time_exit" and d == df.index[40]


def test_run_backtest_rejects_bad_variant():
    with pytest.raises(ValueError):
        backtester.run_backtest(data=pd.DataFrame(), exit_variant="x")
