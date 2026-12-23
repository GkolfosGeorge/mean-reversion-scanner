"""
Monthly picture of the shadow columns: coverage, distributions, daily series.
NO link with returns (that is only allowed at the Phase 3 / 4b / 5b gates).

    python -m experiments.shadow_monitor            # every month with scans
    python -m experiments.shadow_monitor 2027-01
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from experiments.shadow import news_tags

ROOT = Path(__file__).resolve().parent.parent
SCAN_DIR = ROOT / "logs" / "scans"
OUT_DIR = ROOT / "docs" / "shadow"

COVERAGE = {"options (atm_iv)": "shadow_opt_atm_iv", "options (skew)": "shadow_opt_skew",
            "insider": "shadow_ins_n_buys", "news": "shadow_news_n",
            "options v2 (atm_iv)": "shadow_opt_v2_atm_iv", "options v2 (skew)": "shadow_opt_v2_skew",
            "news relevant": "shadow_news_relevant_n"}
DISTRIBUTIONS = ["shadow_opt_atm_iv", "shadow_opt_implied_move", "shadow_opt_pcr_oi",
                 "shadow_opt_pcr_volume", "shadow_opt_skew", "shadow_opt_iv_minus_rv",
                 "shadow_ins_buy_value", "shadow_ins_sell_value", "shadow_news_n",
                 "shadow_opt_v2_atm_iv", "shadow_opt_v2_skew", "shadow_news_relevant_n"]


def load_month(month: str, scan_dir: Path = SCAN_DIR) -> pd.DataFrame:
    frames = [pd.read_csv(f).assign(date=f.name[:10])
              for f in sorted(Path(scan_dir).glob(f"{month}-*_close.csv.gz"))]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(str(c) for c in r) + " |" for r in rows), ""]


def _num(x) -> str:
    return "—" if pd.isna(x) else f"{x:,.3f}" if abs(x) < 100 else f"{x:,.0f}"


def render(month: str, df: pd.DataFrame) -> str:
    # files written before a column existed simply have no value for it
    df = df.reindex(columns=list(dict.fromkeys([*df.columns, *DISTRIBUTIONS, *COVERAGE.values()])))
    out = [f"# Shadow monitor {month}", "",
           f"{df['date'].nunique()} ημέρες scan, {len(df)} γραμμές, {df['ticker'].nunique()} tickers. "
           "Μόνο παρατήρηση: καμία σύνδεση με αποδόσεις.", "", "## Κάλυψη (% γραμμών με τιμή)", ""]
    out += _table(["πηγή", "%"], [[k, f"{100 * df[c].notna().mean():.0f}"] for k, c in COVERAGE.items()])
    out += ["## Κατανομές", ""]
    out += _table(["στήλη", "n", "p10", "median", "p90"],
                  [[c, int(df[c].notna().sum()), *(_num(df[c].astype(float).quantile(q)) for q in (.1, .5, .9))]
                   for c in DISTRIBUTIONS])
    out += ["## Ανά ημέρα", ""]
    days = []
    for d, g in df.groupby("date"):
        days.append([d, len(g), _num(g["shadow_opt_skew"].astype(float).median()),
                     int((g["shadow_ins_cluster_buy"].astype(str) == "True").sum()),
                     int(g["shadow_news_n"].sum())])
    out += _table(["ημέρα", "tickers", "median skew", "cluster buys", "τίτλοι"], days)
    out += ["## Τίτλοι ανά tag και ημέρα", ""]
    out += _table(["ημέρα", *news_tags.TAGS],
                  [[d, *(int(g[f"shadow_news_{t}"].sum()) for t in news_tags.TAGS)]
                   for d, g in df.groupby("date")])
    out += ["## Σφάλματα πηγών", ""]
    errs = df["shadow_errors"].dropna().astype(str).str.split(";").explode()
    errs = errs[errs != ""].value_counts()
    out += _table(["σφάλμα", "γραμμές"], [[k, v] for k, v in errs.items()]) if len(errs) else ["Κανένα.", ""]
    return "\n".join(out)


def main(argv: list[str]) -> None:
    months = argv or sorted({f.name[:7] for f in SCAN_DIR.glob("*_close.csv.gz")})
    for m in months:
        df = load_month(m)
        if df.empty:
            print(f"{m}: no scans")
            continue
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / f"{m}.md").write_text(render(m, df), encoding="utf-8")
        print(f"{m}: {OUT_DIR / f'{m}.md'}")


if __name__ == "__main__":
    main(sys.argv[1:])
