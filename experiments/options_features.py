"""
Phase 4a: daily option features per ticker from the local archive (read-only).
Features only, no return analysis (that is 4b, not before 2027-02-01).

    python -m experiments.options_features

Definitions are those of the live shadow layer (experiments/shadow/options_defs.py):
opt_v1 (nearest expiry >= 7 days) without prefix, opt_v2 (~30 days) as v2_*,
plus put_skew = IV(put ~5% OTM) - ATM IV.
The archive files carry a date but no time, so a row becomes available at the END
of its snapshot day: use it from the next day's Open.
"""

from __future__ import annotations

import logging
import os
from datetime import date
from pathlib import Path

import pandas as pd

from experiments.common import OUTPUT_DIR, ROOT
from experiments.shadow import options_defs

log = logging.getLogger("options_features")
ARCHIVE = Path(os.environ.get("OPTIONS_ARCHIVE_FOLDER") or ROOT / "data_local" / "options")
PRICES = ROOT / "data" / "scanlog_sp500_5y.parquet"      # local cache, for realized vol only
OUT = OUTPUT_DIR / "options_features.parquet"
RENAME = {"open_interest": "openInterest", "implied_volatility": "impliedVolatility"}


def ticker_features(chain: pd.DataFrame, day: date, closes: pd.Series | None) -> dict | None:
    """One ticker of one snapshot. `closes` up to and including `day`."""
    chain = chain.rename(columns=RENAME)
    spot = float(chain["underlying_price"].iloc[0])
    if not spot > 0:
        return None
    rv = options_defs.realized_vol(closes) if closes is not None else float("nan")
    expiries = sorted(chain["expiration"].unique())
    out: dict = {}
    for prefix, picked, features in (
            ("", options_defs.pick_expiry(expiries, day), options_defs.features_from_chain),
            ("v2_", options_defs.pick_expiry_v2(expiries, day), options_defs.features_v2)):
        if picked is None:
            continue
        expiry, days = picked
        one = chain[chain["expiration"] == expiry]
        calls, puts = one[one["option_type"] == "call"], one[one["option_type"] == "put"]
        f = features(calls.reset_index(drop=True), puts.reset_index(drop=True), spot, days, rv)
        f["expiry"] = expiry
        f["put_skew"] = f["iv_put5"] - f["atm_iv"]
        out |= {prefix + k: v for k, v in f.items()}
    return out or None


def build(archive: Path = ARCHIVE, prices: Path = PRICES) -> pd.DataFrame:
    files = sorted(archive.glob("options_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no options_*.parquet in {archive}")
    panel = pd.read_parquet(prices) if prices.exists() else None
    known = set(panel.columns.get_level_values(0)) if panel is not None else set()
    records = []
    for path in files:
        snapshot = pd.read_parquet(path)
        day = pd.Timestamp(snapshot["snapshot_date"].iloc[0]).date()
        for ticker, chain in snapshot.groupby("ticker", sort=True):
            closes = (panel[ticker]["Close"].loc[:pd.Timestamp(day)].dropna()
                      if ticker in known else None)
            f = ticker_features(chain, day, closes)
            if f:
                records.append({"ticker": ticker, "snapshot_date": pd.Timestamp(day),
                                "available_at": pd.Timestamp(day) + pd.Timedelta("23:59:59"), **f})
        log.info("%s: %d rows so far", path.name, len(records))
    return pd.DataFrame(records)


def coverage(table: pd.DataFrame) -> dict:
    per_day = table.groupby("snapshot_date")["ticker"].nunique()
    weekdays = pd.bdate_range(per_day.index.min(), per_day.index.max())
    return {
        "days": int(len(per_day)), "first": str(per_day.index.min().date()),
        "last": str(per_day.index.max().date()),
        "missing_weekdays": [str(d.date()) for d in weekdays.difference(per_day.index)],
        "tickers_per_day": {"min": int(per_day.min()), "median": int(per_day.median()),
                            "max": int(per_day.max())},
        "share_with_value": {c: round(float(table[c].notna().mean()), 3)
                             for c in ("atm_iv", "put_skew", "pcr_oi", "pcr_volume", "iv_minus_rv",
                                       "v2_atm_iv", "v2_put_skew") if c in table},
    }


if __name__ == "__main__":
    import json

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    result = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(OUT, index=False)
    print(json.dumps(coverage(result), indent=1))
