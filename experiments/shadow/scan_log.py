"""
The daily scan log: top 60 of the whole S&P 500 by composite score, core
columns + shadow columns, one file per trading day. First write wins: a rerun
never replaces what was recorded that day.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pandas as pd

import scorer_mr
from config_locked import LOCKED_SCORER

TOP_N = 60
SCAN_DIR = Path("logs") / "scans"
INSIDER_CACHE_DIR = SCAN_DIR / "insider_form4"
SUB_SCORES = ("s_rsi", "s_bb", "s_mr", "s_pcr", "s_stochrsi", "s_williams")
RAW = ("rsi", "pct_b", "z_score", "stoch_k", "williams_r", "atr_percentile", "vol_ratio")


def config_hash() -> str:
    """sha256 of the locked scorer settings + the shared library version."""
    payload = {"scorer": LOCKED_SCORER, "version": version("trading-shared-data")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def top_of_scan(data: pd.DataFrame, top_n: int = TOP_N) -> list[dict]:
    """Same scorer and hard filters as the mail, no score threshold, no sector cap."""
    return scorer_mr.compute_scores(data=data, top_n=top_n, max_per_sector=top_n,
                                    min_score=-999, verbose=False)


def build_table(scored: list[dict], sectors: dict, caps: dict, shadow: dict,
                now: datetime | None = None) -> pd.DataFrame:
    now = now or datetime.now(timezone.utc)
    h = config_hash()
    records = []
    for rank, s in enumerate(scored, 1):
        t = s["ticker"]
        records.append({
            "timestamp": now.isoformat(timespec="seconds"), "rank": rank, "ticker": t,
            "composite_score": s["composite_score"],
            **{k: s.get(k) for k in SUB_SCORES}, **{k: s.get(k) for k in RAW},
            "close": s["price"], "atr": s["atr"],
            "tier": scorer_mr._cap_tier_label(caps.get(t), scorer_mr.CAP_TIERS),
            "sector": sectors.get(t, "Unknown"), "config_hash": h,
            **shadow.get(t, {}),
        })
    return pd.DataFrame(records)


def write_scan(table: pd.DataFrame, bar_date: str, folder: Path = SCAN_DIR) -> Path | None:
    path = Path(folder) / f"{bar_date}_close.csv.gz"
    if table.empty or path.exists():
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return path
