"""
Phase 1 walk-forward evaluation (WORK_PLAN 1.2). Mechanical; reads the 48 run outputs.
    python -m experiments.wf_eval --spy <path to frozen SPY close parquet/csv>

Conventions fixed BEFORE the runs (lab_notebook 2026-12-22):
  * monthly return = equity.pct_change(), attributed to the calendar year of the review
    date it ENDS on. Year Y (test or train) = returns ending in Y.
  * Sharpe for selection/ties = compute_standard_metrics()['sharpe_ratio'] on the window's
    compounded curve (rounded to 0.01). Criterion 1 compares UNROUNDED Sharpe (same formula).
  * trades of a window = trades with entry_date inside the window.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from experiments.common import OUTPUT_DIR, ROOT
from experiments.dsr import deflated_sharpe, monthly_moments

sys.path.insert(0, str(ROOT))
from backtest_metrics import compute_standard_metrics               # noqa: E402
from experiments.wf_grid import GRID                                # noqa: E402
from statistical_validation import trade_significance               # noqa: E402

WF_DIR = OUTPUT_DIR / "wf"
TEST_YEARS = list(range(2015, 2026))
MIN_TRAIN_TRADES = 30
TIE = 0.02
CRIT = {"max_dd": -25.0, "dsr": 0.90, "n_trades": 200}


def load_runs() -> dict:
    runs = {}
    for cid in GRID:
        d = WF_DIR / cid
        if not (d / "DONE").exists():
            raise SystemExit(f"{cid} not finished")
        eq = pd.read_csv(d / "equity.csv", index_col=0, parse_dates=True)["portfolio_value"]
        tr = pd.read_csv(d / "trades.csv", parse_dates=["entry_date", "exit_date"])
        runs[cid] = {"ret": eq.pct_change().dropna(), "equity": eq, "trades": tr}
    return runs


def curve_metrics(ret: pd.Series, trades: pd.DataFrame | None = None) -> dict:
    """compute_standard_metrics on a compounded (start=1.0) curve of monthly returns."""
    vals = np.concatenate([[1.0], (1 + ret.to_numpy()).cumprod()])
    start = ret.index[0] - pd.offsets.MonthBegin(1)
    idx = pd.DatetimeIndex([start, *ret.index])
    eq = pd.DataFrame({"portfolio_value": vals}, index=idx)
    t = trades if trades is not None else pd.DataFrame(columns=["pnl", "pnl_pct"])
    m = compute_standard_metrics(t, eq, 1.0, final_capital=float(vals[-1]),
                                 start_date=idx[0], end_date=idx[-1], periods_per_year=12)
    r = ret.to_numpy()
    m["sharpe_unrounded"] = float(r.mean() / r.std(ddof=1) * np.sqrt(12)) if r.std(ddof=1) > 0 else 0.0
    return m


def window_ret(ret, y0, y1):
    return ret[(ret.index.year >= y0) & (ret.index.year <= y1)]


def window_trades(tr, y0, y1, last_day=None):
    end = pd.Timestamp(last_day or f"{y1}-12-31")
    return tr[(tr.entry_date >= pd.Timestamp(f"{y0}-01-01")) & (tr.entry_date <= end)]


def select(runs, y0, y1, last_day=None) -> tuple[str, list[dict]]:
    """Highest training Sharpe among combos with >=30 entries in window; tie rule from the plan."""
    rows = []
    for cid, r in runs.items():
        ntr = len(window_trades(r["trades"], y0, y1, last_day))
        if ntr < MIN_TRAIN_TRADES:
            continue
        m = curve_metrics(window_ret(r["ret"], y0, y1))
        rows.append({"cid": cid, "sharpe": m["sharpe_ratio"], "maxdd": m["max_drawdown"], "n": ntr})
    best = max(x["sharpe"] for x in rows)
    tied = [x for x in rows if best - x["sharpe"] < TIE]
    tied.sort(key=lambda x: (-x["maxdd"], x["cid"]))   # smaller drawdown = less negative
    return tied[0]["cid"], rows


def load_spy(path) -> pd.Series:
    s = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path, index_col=0, parse_dates=True)
    s = s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s
    s.index = pd.to_datetime(s.index).tz_localize(None)
    return s.sort_index().astype(float)


def spy_returns_at(spy: pd.Series, dates: pd.DatetimeIndex, prev: pd.Timestamp) -> pd.Series:
    pts = pd.DatetimeIndex([prev, *dates])
    px = spy.reindex(spy.index.union(pts)).ffill().loc[pts]
    return px.pct_change().dropna()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spy", required=True)
    a = ap.parse_args()
    runs = load_runs()
    spy = load_spy(a.spy)

    # ── folds ────────────────────────────────────────────────────────────────
    folds, parts, sel_trades = [], [], []
    for y in TEST_YEARS:
        last = "2025-07-31" if y == 2025 else None
        cid, rows = select(runs, y - 4, y - 1)
        r = runs[cid]
        rt = window_ret(r["ret"], y, y)
        parts.append(rt)
        tt = window_trades(r["trades"], y, y, last)
        sel_trades.append(tt)
        mt = {x["cid"]: x for x in rows}[cid]
        folds.append({"test_year": y, "selected": cid, "train_sharpe": mt["sharpe"],
                      "train_maxdd": mt["maxdd"], "n_train_trades": mt["n"],
                      "n_test_trades": len(tt), "n_eligible": len(rows),
                      "test_return_months": len(rt)})
    oos = pd.concat(parts)
    trades_oos = pd.concat(sel_trades)
    prev = runs["c01"]["equity"].index[list(runs["c01"]["equity"].index).index(oos.index[0]) - 1]
    spy_r = spy_returns_at(spy, oos.index, prev)

    m = curve_metrics(oos, trades_oos)
    ms = curve_metrics(spy_r)
    for f in folds:
        y = f["test_year"]
        ro = oos[oos.index.year == y]
        f["oos_ret_pct"] = round(float((1 + ro).prod() - 1) * 100, 2)
        f["spy_ret_pct"] = round(float((1 + spy_r[spy_r.index.year == y]).prod() - 1) * 100, 2)
        f["oos_sharpe"] = curve_metrics(ro)["sharpe_ratio"]
        f["spy_sharpe"] = curve_metrics(spy_r[spy_r.index.year == y])["sharpe_ratio"]

    # ── DSR (N=48; V over the 48 full-period monthly Sharpes) ────────────────
    full_sr = {cid: monthly_moments(r["ret"])[0] for cid, r in runs.items()}
    var_sr = float(np.var(list(full_sr.values()), ddof=1))
    sr_m, sk, ku, T = monthly_moments(oos)
    dsr = deflated_sharpe(sr_m, 48, var_sr, T, sk, ku)

    n_tr = len(trades_oos)
    crit = {
        "1_sharpe_ge_spy": {"strategy": m["sharpe_unrounded"], "spy": ms["sharpe_unrounded"],
                            "pass": bool(m["sharpe_unrounded"] >= ms["sharpe_unrounded"])},
        "2_maxdd": {"value": m["max_drawdown"], "pass": bool(m["max_drawdown"] >= CRIT["max_dd"])},
        "3_dsr": {"value": dsr["dsr"], "pass": bool(dsr["dsr"] >= CRIT["dsr"])},
        "4_trades": {"value": n_tr, "pass": bool(n_tr >= CRIT["n_trades"])},
    }
    verdict = all(c["pass"] for c in crit.values())

    # ── final candidate: one fold with all data ─────────────────────────────
    fin, fin_rows = select(runs, 2011, 2025, "2025-07-31")
    ft = runs[fin]["trades"]
    by_reason = (ft.groupby("exit_reason")["pnl_pct"].agg(["count", "mean", "median"]).round(2)
                 .sort_values("count", ascending=False))
    sig = trade_significance(ft)
    # 2x cost: trade-level approximation (extra 5bp slippage per side + doubled commission is NOT
    # re-simulated; this shaves 0.10pp per trade from pnl_pct), clearly labelled in the report.
    ft2 = ft.assign(pnl_pct=ft["pnl_pct"] - 0.10)
    sig2 = trade_significance(ft2)

    out = {
        "verdict_pass": verdict, "criteria": crit,
        "oos_metrics": {k: m[k] for k in ("annual_return", "sharpe_ratio", "max_drawdown", "n_trades")},
        "spy_metrics": {k: ms[k] for k in ("annual_return", "sharpe_ratio", "max_drawdown")},
        "dsr": {**dsr, "N": 48, "var_sr_monthly": var_sr, "sr_monthly": sr_m,
                "skew": sk, "raw_kurtosis": ku, "T": T},
        "folds": folds,
        "full_period": {cid: {"sharpe": curve_metrics(r["ret"])["sharpe_ratio"],
                              "maxdd": curve_metrics(r["ret"])["max_drawdown"],
                              "annual": curve_metrics(r["ret"])["annual_return"],
                              "n_trades": int(len(r["trades"])), **GRID[cid]}
                        for cid, r in runs.items()},
        "final_candidate": fin,
        "final_by_exit_reason": by_reason.reset_index().to_dict("records"),
        "final_t_cluster": sig["t_cluster"], "final_mean_pnl_pct": sig["mean"],
        "final_t_excl_top10": sig["outliers"].get(10, {}).get("t_cluster_excl_topk"),
        "final_t_cost2x_approx": sig2["t_cluster"],
    }
    (OUTPUT_DIR / "wf_result.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("verdict_pass", "criteria", "oos_metrics", "spy_metrics", "dsr", "final_candidate")},
                     indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
