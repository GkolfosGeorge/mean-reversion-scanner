"""
Shadow insider features, schema ins_v1. Source: SEC Form 4, live (the database
has no insider table). Parsing and rate limiting come from trading-shared-data.

Window: filing_date in the 90 calendar days STRICTLY before the scan date d, so
every row had available_at (= filing_date + 1 trading day) <= d.

insider_cluster_buy (locked Phase 3 definition): >= 2 distinct officers or
directors with transaction_code "P" whose purchases total >= $50,000.

Parsed filings are cached (filings never change), one small delta file per run,
so later runs only download what is new. Insider names are stored hashed.
"""

from __future__ import annotations

import hashlib
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA = "ins_v1"
WINDOW_DAYS = 90
MIN_INSIDERS = 2
MIN_VALUE = 50_000

KEYS = ("n_buys", "n_buyers", "buy_value", "sell_value", "cluster_buy")
COLUMNS = ["ticker", "accession_number", "filing_date", "insider", "is_officer",
           "is_director", "transaction_code", "shares", "price_per_share", "transaction_index"]


def empty() -> dict:
    return {k: np.nan for k in KEYS}


def features(tx: pd.DataFrame, asof: date) -> dict:
    """tx: COLUMNS rows of ONE ticker."""
    lo = (asof - timedelta(days=WINDOW_DAYS)).isoformat()
    w = tx[(tx["filing_date"] >= lo) & (tx["filing_date"] < asof.isoformat())]
    w = w.assign(value=w["shares"] * w["price_per_share"])
    buys, sells = w[w["transaction_code"] == "P"], w[w["transaction_code"] == "S"]
    # a joint filing repeats each transaction once per owner: count its $ once
    one = ["accession_number", "transaction_index"]
    insiders = buys[buys["is_officer"].astype(bool) | buys["is_director"].astype(bool)]
    return {
        "n_buys": int(len(buys.drop_duplicates(one))),
        "n_buyers": int(buys["insider"].nunique()),
        "buy_value": float(buys.drop_duplicates(one)["value"].sum()),
        "sell_value": float(sells.drop_duplicates(one)["value"].sum()),
        "cluster_buy": bool(insiders["insider"].nunique() >= MIN_INSIDERS
                            and insiders.drop_duplicates(one)["value"].sum() >= MIN_VALUE),
    }


def load_cache(folder: Path) -> pd.DataFrame:
    files = sorted(Path(folder).glob("*.csv.gz"))
    if not files:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat([pd.read_csv(f, dtype={"filing_date": str, "insider": str}) for f in files],
                     ignore_index=True)


def save_delta(rows: list[pd.DataFrame], folder: Path, stamp: str) -> None:
    if not rows:
        return
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(folder / f"{stamp}.csv.gz", index=False)


def _hash(name) -> str:
    return hashlib.sha1(str(name).strip().upper().encode()).hexdigest()[:12]


def _rows_for_filing(xml: str, ticker: str, cik: int, filing: dict) -> pd.DataFrame:
    from insider_transactions import parse_form4_xml

    df = parse_form4_xml(xml, ticker, cik, filing["accession_number"], filing["filing_date"])
    df = df.assign(insider=df["insider_name"].map(_hash))[COLUMNS]
    if df.empty:   # placeholder, so a filing without stock transactions is not fetched again
        df = pd.DataFrame([{**dict.fromkeys(COLUMNS), "ticker": ticker,
                            "accession_number": filing["accession_number"],
                            "filing_date": filing["filing_date"]}])
    return df


def fetch_insider(ticker: str, asof: date, cache: pd.DataFrame, new_rows: list,
                  deadline: float) -> dict:
    """Raises on any gap (no CIK, SEC error, budget): a partial count would look like a real one."""
    import insider_transactions as sec
    from ticker_provider import get_cik_for_ticker

    if time.time() > deadline:
        raise TimeoutError("budget")
    cik = get_cik_for_ticker(ticker)
    if cik is None:
        raise LookupError("no_cik")
    since = (asof - timedelta(days=WINDOW_DAYS)).isoformat()
    filings = sec.fetch_form4_index(cik, since_date=since)
    # the library returns [] both for "no filings" and for a failed request
    if not filings and sec._get_json(sec.SUBMISSIONS_URL.format(cik=cik)) is None:
        raise ConnectionError("sec_index")

    known = cache[cache["ticker"] == ticker]
    pending = [d for d in new_rows if len(d) and d["ticker"].iloc[0] == ticker]     # earlier attempt
    if pending:
        known = pd.concat([d for d in (known, *pending) if len(d)], ignore_index=True)
    have = set(known["accession_number"])
    fresh = []
    for f in filings:
        if f["accession_number"] in have:
            continue
        if time.time() > deadline:
            raise TimeoutError("budget")
        xml = sec.fetch_ownership_xml(cik, f["accession_number"], f["primary_document"])
        if xml is None:
            raise ConnectionError("sec_filing")
        fresh.append(_rows_for_filing(xml, ticker, cik, f))
        new_rows.append(fresh[-1])      # kept even if a later filing fails
    frames = [d for d in (known, *fresh) if len(d)]
    tx = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    return features(tx, asof)
