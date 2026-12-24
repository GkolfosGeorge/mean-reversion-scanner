"""
Phase 3.0: coverage of the local insider archive, 2011-2025 (read-only).

    python -m experiments.insider_coverage
"""

from __future__ import annotations

import pandas as pd

from experiments.common import GOLDEN_DIR, ROOT, load_membership

ARCHIVE = ROOT / "data_local" / "insider_transactions" / "insider_transactions.parquet"
LOOKBACK = pd.Timedelta(days=365)


def covered(filings: dict, ticker: str, day: pd.Timestamp) -> bool:
    """True if the ticker has a filing in the 365 days before `day` (day excluded)."""
    dates = filings.get(ticker)
    if dates is None:
        return False
    i = dates.searchsorted(day - LOOKBACK)
    return bool(i < len(dates) and dates[i] < day)


def table(insider: pd.DataFrame, membership: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    insider = insider.assign(filing=pd.to_datetime(insider["filing_date"], errors="coerce"))
    filings = {t: pd.DatetimeIndex(g["filing"].dropna().sort_values()) for t, g in insider.groupby("ticker")}
    entry = pd.to_datetime(trades["entry_date"])
    rows = []
    for year in range(2011, 2026):
        lo, hi = pd.Timestamp(year, 1, 1), pd.Timestamp(year, 12, 31)
        in_year = insider[insider["filing"].between(lo, hi)]
        member = membership[(membership["date_added"] <= hi)
                            & (membership["date_removed"].isna() | (membership["date_removed"] >= lo))]
        members = set(member["ticker"])
        year_trades = trades[entry.dt.year == year]
        hits = sum(covered(filings, r.ticker, pd.Timestamp(r.entry_date)) for r in year_trades.itertuples())
        rows.append({
            "year": year, "rows": len(in_year), "tickers": in_year["ticker"].nunique(),
            "members_pct": round(100 * len(members & set(in_year["ticker"])) / len(members), 1) if members else None,
            "trades": len(year_trades),
            "trades_covered_pct": round(100 * hits / len(year_trades), 1) if len(year_trades) else None,
        })
    return pd.DataFrame(rows)


def main() -> None:
    result = table(pd.read_parquet(ARCHIVE), load_membership(),
                   pd.read_csv(GOLDEN_DIR / "trades.csv"))
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
