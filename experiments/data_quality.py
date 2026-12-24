"""
Phase 6.2: price data quality on the frozen snapshot. Report only, nothing is fixed.

    python -m experiments.data_quality      -> docs/data_quality.md
"""

from __future__ import annotations

import pandas as pd

from experiments.common import ROOT, load_snapshot

GAP_DAYS = 5        # missing trading days inside a ticker's own history
JUMP = 0.40         # |daily close change| on split/dividend-adjusted prices
OUT = ROOT / "docs" / "data_quality.md"


def check_ticker(df: pd.DataFrame, calendar: pd.DatetimeIndex) -> dict:
    """`df`: one ticker's OHLCV; `calendar`: all trading days of the panel."""
    df = df.dropna(subset=["Close"])
    if df.empty:
        return {"gaps": [], "zero_volume": 0, "jumps": []}
    position = calendar.get_indexer(df.index)
    missing = pd.Series(position, index=df.index).diff() - 1
    change = df["Close"].pct_change()
    return {
        "gaps": [(str(d.date()), int(n)) for d, n in missing[missing > GAP_DAYS].items()],
        "zero_volume": int((df["Volume"] == 0).sum()),
        "jumps": [(str(d.date()), round(float(v), 3)) for d, v in change[change.abs() > JUMP].items()],
    }


def render(results: dict, first: str, last: str) -> str:
    gaps = sorted(((n, t, d) for t, r in results.items() for d, n in r["gaps"]), reverse=True)
    jumps = sorted(((abs(v), v, t, d) for t, r in results.items() for d, v in r["jumps"]),
                   reverse=True)
    zero = sorted(((r["zero_volume"], t) for t, r in results.items() if r["zero_volume"]),
                  reverse=True)
    lines = [
        "# Ποιότητα δεδομένων τιμών (Φάση 6.2)", "",
        f"Παγωμένο snapshot, {len(results)} tickers, {first} έως {last}. Μόνο αναφορά: δεν διορθώθηκε τίποτα.", "",
        "| Έλεγχος | Περιστατικά | Tickers |", "|---|---|---|",
        f"| Κενό > {GAP_DAYS} trading days | {len(gaps)} | {len({g[1] for g in gaps})} |",
        f"| Ημέρες με μηδενικό volume | {sum(n for n, _ in zero)} | {len(zero)} |",
        f"| Μεταβολή close > {JUMP:.0%} σε μία μέρα (adjusted) | {len(jumps)} | {len({j[2] for j in jumps})} |",
        "", "## 15 μεγαλύτερα κενά", "", "| Ticker | Επιστροφή | Trading days που λείπουν |", "|---|---|---|",
        *[f"| {t} | {d} | {n} |" for n, t, d in gaps[:15]],
        "", "## 15 μεγαλύτερες μεταβολές", "", "| Ticker | Ημέρα | Μεταβολή |", "|---|---|---|",
        *[f"| {t} | {d} | {v:+.0%} |" for _, v, t, d in jumps[:15]],
        "", "## 10 tickers με τις περισσότερες ημέρες μηδενικού volume", "",
        "| Ticker | Ημέρες |", "|---|---|", *[f"| {t} | {n} |" for n, t in zero[:10]], "",
    ]
    return "\n".join(lines)


def main() -> None:
    data, _ = load_snapshot()
    results = {t: check_ticker(data[t], data.index)
               for t in data.columns.get_level_values(0).unique()}
    OUT.write_text(render(results, str(data.index.min().date()), str(data.index.max().date())),
                   encoding="utf-8")
    print(OUT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
