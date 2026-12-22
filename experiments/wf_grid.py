"""
Phase 1 grid: 48 fixed combinations (WORK_PLAN 1.2). No other combination exists.
config_id = c01..c48 in itertools.product order: exit(6) x target(2) x threshold(2) x weights(2).
"""
from __future__ import annotations

import copy
import itertools

from config_locked import LOCKED_SCORER, assert_single_change, baseline_kwargs

EXITS = [
    ("baseline", {}),
    ("A_no_breakeven", {"atr_trail_mult": 2.5}),
    ("A_no_breakeven", {"atr_trail_mult": 3.5}),
    ("B_time_exit", {"time_exit_days": 20}),
    ("B_time_exit", {"time_exit_days": 40}),
    ("B_time_exit", {"time_exit_days": 60}),
]
TARGETS = [6.0, 8.0]
THRESHOLDS = [6.0, 7.0]
WEIGHTS = {
    "P0": dict(LOCKED_SCORER),
    "P1": dict(LOCKED_SCORER, w_rsi=0.25, w_bb=0.10, w_mr=0.30, w_stochrsi=0.10, w_williams=0.10),
}
ALLOWED = {"exit_variant", "time_exit_days", "atr_trail_mult", "target_atr_mult",
           "signal_threshold", "scorer_weights"}


def _build() -> dict:
    grid = {}
    for i, ((ev, ex), tgt, thr, wk) in enumerate(
            itertools.product(EXITS, TARGETS, THRESHOLDS, WEIGHTS), start=1):
        cid = f"c{i:02d}"
        grid[cid] = {"config_id": cid, "exit_variant": ev, **ex,
                     "target_atr_mult": tgt, "signal_threshold": thr, "weights": wk}
    return grid


GRID = _build()
assert len(GRID) == 48


def make_kwargs(cid: str, data, membership) -> dict:
    s = GRID[cid]
    kw = baseline_kwargs(data, membership)
    kw["exit_variant"] = s["exit_variant"]
    if "time_exit_days" in s:
        kw["time_exit_days"] = s["time_exit_days"]
    if "atr_trail_mult" in s:
        kw["atr_trail_mult"] = s["atr_trail_mult"]
    kw["target_atr_mult"] = s["target_atr_mult"]
    kw["signal_threshold"] = s["signal_threshold"]
    kw["scorer_weights"] = copy.deepcopy(WEIGHTS[s["weights"]])
    assert_single_change(kw, allowed=ALLOWED)
    assert kw["scorer_weights"] in (WEIGHTS["P0"], WEIGHTS["P1"])
    return kw
