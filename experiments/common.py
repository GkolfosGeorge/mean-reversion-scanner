"""
Shared loading + frozen snapshot for all experiments.
Κοινή φόρτωση δεδομένων και παγωμένο snapshot για όλα τα πειράματα.

load_data() / load_membership() reproduce the notebook cells "#3" and "#4":
same function, same universe, same DATA_PERIOD, same cache file.

ONE deliberate difference / ΜΙΑ σκόπιμη διαφορά: the notebook refreshes the
cache from yfinance when it is older than 24h. Here the default is read-only
(refresh=False), so that building a snapshot never downloads anything and never
rewrites the cache.

Usage:
    python -m experiments.common        # build today's frozen snapshot
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "experiments" / "output"
FROZEN_DIR = OUTPUT_DIR / "frozen"
GOLDEN_DIR = ROOT / "tests" / "golden"

# Notebook cell "#2 Configuration cell"
UNIVERSE = "sp500"
DATA_PERIOD = "max"
UNIVERSE_START = "2010-01-01"
UNIVERSE_END = "2026-12-31"   # membership window, NOT a backtest end date
DATA_CACHE_HOURS = 24


def load_data(refresh: bool = False) -> pd.DataFrame:
    """OHLCV panel exactly as the notebook loads it."""
    from data_engine import download_universe_data, is_cache_valid
    from membership_local import get_universe_as_of_local

    with contextlib.chdir(ROOT):   # the shared library uses relative paths
        if not refresh:
            tickers = get_universe_as_of_local(start=UNIVERSE_START, end=UNIVERSE_END)
            stem = DATA_DIR / f"{UNIVERSE}_{DATA_PERIOD}"
            if not is_cache_valid(
                file_path=stem.with_suffix(".parquet"),
                meta_path=Path(f"{stem}_meta.json"),
                tickers=tickers,
                period=DATA_PERIOD,
                max_age_hours=float("inf"),
            ):
                raise RuntimeError(
                    f"No usable cache at {stem}.parquet. Run the notebook data cell "
                    "first, or call load_data(refresh=True) deliberately."
                )
        return download_universe_data(
            index_name=UNIVERSE, start=UNIVERSE_START, end=UNIVERSE_END,
            period=DATA_PERIOD, folder_path="data",
            max_age_hours=DATA_CACHE_HOURS if refresh else float("inf"),
        )


def load_membership() -> pd.DataFrame:
    """Point-in-time membership table, as in the notebook."""
    from membership_local import get_membership_table_local

    return get_membership_table_local(csv_path=str(DATA_DIR / "sp500_membership.csv"))


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def freeze_snapshot(stamp: str | None = None) -> dict:
    """Write data + membership parquet and a manifest. Never overwrites."""
    stamp = stamp or date.today().strftime("%Y%m%d")
    data_path = FROZEN_DIR / f"data_{stamp}.parquet"
    memb_path = FROZEN_DIR / f"membership_{stamp}.parquet"
    if data_path.exists() or memb_path.exists():
        raise FileExistsError(f"Snapshot {stamp} already exists — it is frozen.")
    FROZEN_DIR.mkdir(parents=True, exist_ok=True)

    data, membership = load_data(), load_membership()
    data.to_parquet(data_path)
    membership.to_parquet(memb_path)

    # Round-trip check: what experiments read is what the loader produced.
    pd.testing.assert_frame_equal(pd.read_parquet(data_path), data, check_exact=True)

    manifest = {
        "created": date.today().isoformat(),
        "stamp": stamp,
        "data": {
            "file": data_path.name,
            "sha256": sha256_of(data_path),
            "shape": list(data.shape),
            "first_date": str(data.index.min().date()),
            "last_date": str(data.index.max().date()),
            "n_tickers": int(data.columns.get_level_values(0).nunique()),
        },
        "membership": {
            "file": memb_path.name,
            "sha256": sha256_of(memb_path),
            "shape": list(membership.shape),
            "first_date_added": str(membership["date_added"].min().date()),
            "last_date_added": str(membership["date_added"].max().date()),
        },
    }
    (FROZEN_DIR / "frozen_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load_snapshot(manifest: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load the frozen snapshot and verify its sha256.
    Default: the snapshot the golden run was made on.
    """
    if manifest is None:
        manifest = json.loads((GOLDEN_DIR / "manifest.json").read_text())["snapshot"]
    out = []
    for key in ("data", "membership"):
        path = FROZEN_DIR / manifest[key]["file"]
        if not path.exists():
            raise FileNotFoundError(f"Frozen snapshot missing: {path}")
        if sha256_of(path) != manifest[key]["sha256"]:
            raise RuntimeError(f"Frozen snapshot changed (sha256 mismatch): {path}")
        out.append(pd.read_parquet(path))
    return out[0], out[1]


if __name__ == "__main__":
    print(json.dumps(freeze_snapshot(), indent=2))
