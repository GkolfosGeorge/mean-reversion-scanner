"""
Worker for the 48 Phase-1 runs. One full run per config, never repeated.
    python -m experiments.wf_run [--ids c01 c02 ...] [--debug]
Several workers can run at once: a config is claimed with an exclusive CLAIM file.
If a run crashed, delete its CLAIM file and restart the worker (SAME config, no change).
--debug: 2019-01-01 -> 2019-12-31 on c01 only, output elsewhere (not a research run).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
import traceback

import pandas as pd

from experiments.common import OUTPUT_DIR, ROOT, load_snapshot

sys.path.insert(0, str(ROOT))
import backtester                                                   # noqa: E402
from experiments.wf_grid import GRID, make_kwargs                   # noqa: E402

WF_DIR = OUTPUT_DIR / "wf"


def run_one(cid, data, membership, out_dir, debug=False):
    kw = make_kwargs(cid, data, membership)
    if debug:
        kw["start_date"], kw["end_date"] = "2019-01-01", "2019-12-31"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(out_dir / "log.txt", "w", encoding="utf-8") as f, contextlib.redirect_stdout(f):
        res = backtester.run_backtest(**kw)
    res["equity"].to_csv(out_dir / "equity.csv", lineterminator="\n")
    res["trades"].to_csv(out_dir / "trades.csv", index=False, lineterminator="\n")
    summ = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
            for k, v in res["summary"].items()}
    (out_dir / "summary.json").write_text(json.dumps(
        {"spec": GRID[cid], "summary": summ, "seconds": round(time.time() - t0)}, indent=1))
    (out_dir / "DONE").write_text("ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", default=list(GRID))
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()

    # run_backtest downloads SPY only for a cosmetic benchmark_return: block (offline, deterministic)
    backtester.yf.download = lambda *x, **k: pd.DataFrame()
    data, membership = load_snapshot()

    if a.debug:
        run_one("c01", data, membership, OUTPUT_DIR / "wf_debug" / "c01", debug=True)
        print("debug done")
        return 0
    for cid in a.ids:
        d = WF_DIR / cid
        d.mkdir(parents=True, exist_ok=True)
        if (d / "DONE").exists():
            continue
        try:
            fd = os.open(d / "CLAIM", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            continue
        print(time.strftime("%H:%M:%S"), "start", cid, flush=True)
        try:
            run_one(cid, data, membership, d)
            print(time.strftime("%H:%M:%S"), "done", cid, flush=True)
        except Exception:
            traceback.print_exc()
            print("FAILED", cid, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
