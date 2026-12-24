"""Phase 2b forward paper log, on synthetic data (offline)."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from experiments import forward_paper as fp

DAYS = pd.bdate_range("2027-01-04", "2027-06-30")
HISTORY = pd.bdate_range("2025-01-01", "2027-06-30")
LATE = datetime(2030, 1, 1, tzinfo=timezone.utc)          # every bar is closed


def frame(close: np.ndarray, index=HISTORY) -> pd.DataFrame:
    close = pd.Series(close, index=index)
    return pd.DataFrame({"Open": close, "High": close * 1.001, "Low": close * 0.999,
                         "Close": close, "Volume": 1_000_000.0})


def panel(**series) -> pd.DataFrame:
    return pd.concat({t: frame(v) for t, v in series.items()}, axis=1)


@pytest.fixture
def scores(monkeypatch):
    """Fixed score per ticker, so the tests control what gets bought."""
    table = {"AAA": 8.0, "BBB": 7.0, "CCC": 5.0}

    def fake(df, date, **kw):
        ticker = df.attrs.get("ticker") or {100.0: "AAA", 50.0: "BBB", 20.0: "CCC"}[
            round(float(df["Volume"].iloc[0]) / 10_000)]
        return {"signal_score": table[ticker], "atr": float(df.loc[:date, "Close"].iloc[-1]) * 0.02}

    monkeypatch.setattr(fp.backtester, "_compute_mr_score_at_date", fake)
    return table


def flat_data(days=HISTORY) -> pd.DataFrame:
    """Flat prices; the Volume level tells the fake scorer which ticker it sees."""
    out = {}
    for ticker, price in (("AAA", 100.0), ("BBB", 50.0), ("CCC", 20.0), ("SPY", 400.0)):
        df = frame(np.full(len(HISTORY), price))
        df["Volume"] = price * 10_000
        out[ticker] = df
    return pd.concat(out, axis=1).loc[days[0]:days[-1]]


def run(data, folder, start="2027-01-04"):
    """One update per trading day, as the workflow does."""
    states = None
    for day in data.index[data.index >= start]:
        states = fp.update(data.loc[:day], ["AAA", "BBB", "CCC"], LATE, folder=folder)
    return states


def read(folder, variant, name):
    path = folder / variant / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["exit_date"])


def test_only_exit_settings_differ_from_the_locked_config():
    base = fp.variant_config("fwd_baseline")
    for name in fp.VARIANTS:
        cfg = fp.variant_config(name)
        changed = {k for k in base if base[k] != cfg[k]}
        assert changed <= {"exit_variant", "time_exit_days"}
    assert base["signal_threshold"] == 6.0 and base["target_atr_mult"] == 6.0


def test_entries_only_at_month_start_and_filled_next_open(scores, tmp_path):
    data = flat_data()
    states = run(data.loc[:"2027-02-03"], tmp_path)
    for state in states.values():
        # first trading day of February is the 1st: decided then, filled on the 2nd
        assert {p["entry_date"] for p in state["positions"].values()} == {"2027-02-02"}
        assert set(state["positions"]) == {"AAA", "BBB"}            # CCC is below 6.0
    equity = read(tmp_path, "fwd_baseline", "equity")
    assert (equity.loc[equity["date"] < "2027-02-02", "n_positions"] == 0).all()
    pos = states["fwd_baseline"]["positions"]["AAA"]
    assert pos["entry_price"] == pytest.approx(100.0 * 1.0005)
    assert pos["shares"] * pos["entry_price"] == pytest.approx(10_000 / 5)


def test_time_exit_after_20_and_40_trading_days(scores, tmp_path):
    scores["BBB"] = 5.5                                             # AAA only
    data = flat_data()
    run(data.loc[:"2027-04-30"], tmp_path)
    after_entry = data.index[data.index > "2027-02-02"]
    for variant, n in (("fwd_B20", 20), ("fwd_B40", 40)):
        first = read(tmp_path, variant, "trades").iloc[0]
        assert first["exit_reason"] == "time_exit"
        assert first["exit_date"] == after_entry[n - 1].strftime("%Y-%m-%d")
    # baseline on flat prices: breakeven stop on the first day after the 15-day guard
    first = read(tmp_path, "fwd_baseline", "trades").iloc[0]
    assert first["exit_reason"] == "stop_breakeven" and first["exit_date"] == "2027-02-17"


def test_second_run_on_the_same_day_changes_nothing(scores, tmp_path):
    data = flat_data().loc[:"2027-03-15"]
    run(data, tmp_path)
    files = sorted(tmp_path.rglob("*.*"))
    before = [f.read_bytes() for f in files]
    fp.update(data, ["AAA", "BBB", "CCC"], LATE, folder=tmp_path)
    assert sorted(tmp_path.rglob("*.*")) == files and [f.read_bytes() for f in files] == before


def test_missed_runs_are_caught_up(scores, tmp_path):
    data = flat_data().loc[:"2027-03-15"]
    run(data, tmp_path / "daily")
    fp.update(data.loc[:"2027-01-04"], ["AAA", "BBB", "CCC"], LATE, folder=tmp_path / "gap")
    fp.update(data, ["AAA", "BBB", "CCC"], LATE, folder=tmp_path / "gap")
    for variant in fp.VARIANTS:
        for name in ("equity", "trades"):
            pd.testing.assert_frame_equal(read(tmp_path / "daily", variant, name),
                                          read(tmp_path / "gap", variant, name))


def test_bar_of_an_open_session_is_not_processed(scores, tmp_path):
    data = flat_data().loc[:"2027-02-01"]
    midday = datetime(2027, 2, 1, 17, tzinfo=timezone.utc)          # 12:00 New York
    states = fp.update(data, ["AAA"], midday, folder=tmp_path)
    assert states["fwd_baseline"]["last_processed"] == "2027-01-29"


def test_future_prices_do_not_change_past_decisions(scores, tmp_path):
    """Future poisoning: bars after T are noise, everything up to T is identical."""
    cut = "2027-03-10"
    clean = flat_data().loc[:"2027-05-31"]
    poisoned = clean.copy()
    rng = np.random.default_rng(1)
    after = poisoned.index > cut
    for col in poisoned.columns:
        if col[1] != "Volume":
            poisoned.loc[after, col] *= rng.uniform(0.5, 1.5, after.sum())
    run(clean, tmp_path / "a")
    run(poisoned, tmp_path / "b")
    for variant in fp.VARIANTS:
        for name, col in (("equity", "date"), ("trades", "exit_date")):
            a, b = read(tmp_path / "a", variant, name), read(tmp_path / "b", variant, name)
            pd.testing.assert_frame_equal(
                a[a[col] <= cut].drop(columns="spy_value", errors="ignore"),
                b[b[col] <= cut].drop(columns="spy_value", errors="ignore"))


def test_split_after_entry_does_not_trigger_a_stop(scores, tmp_path):
    data = flat_data().loc[:"2027-02-05"]
    run(data, tmp_path)
    split = flat_data().loc[:"2027-02-08"].copy()
    for field in ("Open", "High", "Low", "Close"):
        split[("AAA", field)] /= 10                                 # 10:1, history re-adjusted
    states = fp.update(split, ["AAA", "BBB", "CCC"], LATE, folder=tmp_path)
    pos = states["fwd_baseline"]["positions"]["AAA"]
    assert pos["entry_price"] == pytest.approx(10.005)
    equity = read(tmp_path, "fwd_baseline", "equity")
    assert equity["value"].iloc[-1] == pytest.approx(equity["value"].iloc[-2])


def test_mail_line(scores, tmp_path):
    assert "δεν έχει ξεκινήσει" in fp.mail_line(tmp_path)
    run(flat_data().loc[:"2027-02-05"], tmp_path)
    line = fp.mail_line(tmp_path)
    assert "από 2027-01-04 έως 2027-02-05" in line
    assert all(x in line for x in ("baseline", "B20", "B40", "SPY 10,000", "2 θέσεις"))
