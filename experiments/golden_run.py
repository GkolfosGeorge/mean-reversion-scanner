"""
Golden run (Phase 0.4): the locked baseline on the frozen snapshot.
Τρέχει ΜΙΑ φορά και γράφει το tests/golden/ (μετά τη Φάση 0 είναι Tier 0).

    python -m experiments.golden_run
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
from contextlib import redirect_stdout
from datetime import date

import numpy as np
import pandas as pd

from experiments.common import FROZEN_DIR, GOLDEN_DIR, OUTPUT_DIR, ROOT, load_snapshot

sys.path.insert(0, str(ROOT))
import backtester                                                        # noqa: E402
from config_locked import (BASELINE_TOLERANCE, EXPECTED_BASELINE,        # noqa: E402
                           assert_single_change, baseline_kwargs)

METRIC_KEYS = [
    "total_return", "annual_return", "n_trades", "win_rate", "avg_win",
    "avg_loss", "profit_factor", "max_drawdown", "sharpe_ratio",
    "sortino_ratio", "calmar_ratio", "expectancy_pct", "expectancy_abs",
    "final_capital", "total_transaction_costs",
]


def check_tolerance(metrics: dict) -> list[dict]:
    """Compare with EXPECTED_BASELINE inside BASELINE_TOLERANCE."""
    exp, tol = EXPECTED_BASELINE, BASELINE_TOLERANCE
    checks = [
        ("annual_return_pct", "annual_return", tol["annual_return_pct"]),
        ("sharpe", "sharpe_ratio", tol["sharpe"]),
        ("max_drawdown_pct", "max_drawdown", tol["max_drawdown_pct"]),
        ("n_trades", "n_trades", tol["n_trades_rel"] * exp["n_trades"]),
    ]
    out = []
    for exp_key, got_key, allowed in checks:
        diff = float(metrics[got_key]) - float(exp[exp_key])
        out.append({"metric": exp_key, "expected": exp[exp_key],
                    "got": float(metrics[got_key]), "diff": round(diff, 4),
                    "tolerance": round(float(allowed), 4),
                    "ok": bool(abs(diff) <= allowed + 1e-9)})
    return out


def main() -> int:
    if (GOLDEN_DIR / "trades.csv").exists():
        raise SystemExit("tests/golden/trades.csv already exists — golden is Tier 0.")

    snapshot = json.loads((FROZEN_DIR / "frozen_manifest.json").read_text())
    data, membership = load_snapshot(snapshot)

    kw = baseline_kwargs(data, membership)
    assert_single_change(kw, allowed=set())

    log = io.StringIO()
    with redirect_stdout(log):
        res = backtester.run_backtest(**kw)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "golden_run.log").write_text(log.getvalue(), encoding="utf-8")

    trades, summary = res["trades"], res["summary"]
    metrics = {k: (int(summary[k]) if k == "n_trades" else float(summary[k]))
               for k in METRIC_KEYS}
    checks = check_tolerance(metrics)

    by_reason = (trades.groupby("exit_reason")["pnl_pct"]
                       .agg(["count", "mean", "median"])
                       .sort_values("count", ascending=False))
    pnl_share = trades.groupby("exit_reason")["pnl"].sum() / trades["pnl"].sum() * 100
    breakdown = {
        r: {"count": int(row["count"]), "mean_pnl_pct": round(float(row["mean"]), 2),
            "median_pnl_pct": round(float(row["median"]), 2),
            "share_of_total_pnl_pct": round(float(pnl_share[r]), 1)}
        for r, row in by_reason.iterrows()
    }

    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    trades.to_csv(GOLDEN_DIR / "trades.csv", index=False, lineterminator="\n")
    res["equity"].to_csv(OUTPUT_DIR / "golden_equity.csv", lineterminator="\n")
    (GOLDEN_DIR / "metrics.json").write_text(json.dumps(
        {"metrics": metrics, "tolerance_check": checks, "by_exit_reason": breakdown},
        indent=2))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    (GOLDEN_DIR / "manifest.json").write_text(json.dumps({
        "date": date.today().isoformat(),
        "git_commit": commit,
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "snapshot": snapshot,
    }, indent=2))

    print(json.dumps({"metrics": metrics, "checks": checks, "by_exit_reason": breakdown}, indent=2))
    return 0 if all(c["ok"] for c in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
