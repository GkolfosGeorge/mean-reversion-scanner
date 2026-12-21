"""
mail_audit.py — READ-ONLY check of the mega-cap mail: for EVERY company in the
chosen tiers, why is it in the mail or not? (17/11/2026)

The mail (mega_cap_alert.py) keeps a company only if ALL of these hold:
    1. it is in today's S&P 500 list            (ticker_provider.get_tickers)
    2. Yahoo returned a market cap for it       (sector_lookup, cached 3 days)
       → a company with NO market cap is dropped SILENTLY, in no tier at all
    3. its market cap is in ALERT_CAP_TIERS      (tier 4 = $150–500B, 5 = $500B+)
    4. price data, average volume ≥ 500k
    5. RSI(14) ≤ 50                              (scorer_mr.RSI_MAX: "not overbought")
    6. composite score ≥ 6.5                     (ALERT_SCORE_THRESHOLD)
This script scores EVERY company with the same code, but with filters 4–6 turned
off, and prints each one with the first rule it fails. Nothing is sent, nothing
is changed in the mail.

Example line:
    MSFT  $3,050B  5  RSI 41  score 5.8  1 day −2.1%  5 days −4.0%  → score 5.8 < 6.5
i.e. it fell, it is below RSI 50, but not oversold enough for the 6.5 bar.

    python mail_audit.py                 tiers of the mail (ALERT_CAP_TIERS)
    python mail_audit.py --tiers 3 4 5   what-if: also $50–150B
    python mail_audit.py --all           the whole S&P 500
→ data/mail_audit.csv
"""

import os
import sys

import pandas as pd

import mega_cap_alert as M
import scorer_mr
from data_engine import download_sp500_data
from sector_lookup import get_sectors_and_caps
from ticker_provider import get_tickers

OUT = os.path.join(M.DATA_FOLDER, "mail_audit.csv")


def verdict(s: dict, threshold: float) -> str:
    """First rule of the mail that this (fully scored) company fails, or 'ΣΤΟ MAIL'."""
    if s["avg_volume"] is not None and s["avg_volume"] < scorer_mr.MIN_AVG_VOLUME:
        return f"όγκος {s['avg_volume'] / 1e3:,.0f}k < 500k"
    if s["rsi"] > scorer_mr.RSI_MAX:
        return f"RSI {s['rsi']:.0f} > {scorer_mr.RSI_MAX:.0f}"
    if s["composite_score"] < threshold:
        return f"score {s['composite_score']:.1f} < {threshold}"
    return "ΣΤΟ MAIL"


def change(close: pd.Series, days: int):
    c = close.dropna()
    return c.iloc[-1] / c.iloc[-1 - days] - 1 if len(c) > days else None


def main() -> None:
    tiers = list(M.ALERT_CAP_TIERS)
    if "--tiers" in sys.argv:
        tiers = [int(x) for x in sys.argv[sys.argv.index("--tiers") + 1:] if x.isdigit()]
    if "--all" in sys.argv:
        tiers = sorted(scorer_mr.CAP_TIERS)

    tickers = get_tickers(M.UNIVERSE)
    sectors, caps = get_sectors_and_caps(tickers, folder_path=M.DATA_FOLDER, universe_name=M.UNIVERSE)
    no_cap = sorted(t for t in tickers if caps.get(t) is None)
    chosen = [t for t in tickers if caps.get(t) is not None and M._in_target_tiers(caps[t], tiers)]
    print(f"S&P 500: {len(tickers)} · χωρίς market cap από Yahoo (ΑΘΟΡΥΒΑ εκτός mail): {len(no_cap)}"
          + (f" → {', '.join(no_cap)}" if no_cap else ""))
    print(f"Tiers {tiers}: {len(chosen)} εταιρείες · κανόνας mail: RSI ≤ {scorer_mr.RSI_MAX:.0f}"
          f" και score ≥ {M.ALERT_SCORE_THRESHOLD}\n")

    data = download_sp500_data(chosen, folder_path=M.DATA_FOLDER,
                               universe_name=f"audit_tiers{'_'.join(map(str, tiers))}")
    scored = scorer_mr.compute_scores(
        data=data, sectors=sectors, market_caps=caps, top_n=len(chosen), max_per_sector=len(chosen),
        min_score=-999, rsi_max=999, min_avg_volume=0, verbose=False)
    by_t = {s["ticker"]: s for s in scored}

    rows = []
    for t in chosen:
        s = by_t.get(t)
        try:
            close = data[t]["Close"].dropna()
            last_day = close.index[-1].date()
            vol = data[t]["Volume"].rolling(scorer_mr.VOLUME_PERIOD).mean().iloc[-1] \
                if hasattr(scorer_mr, "VOLUME_PERIOD") else None
        except Exception:
            close, last_day, vol = pd.Series(dtype=float), None, None
        r = {"ticker": t, "mcap_bn": round(caps[t] / 1e9), "tier": next(
                k for k, (lo, hi) in scorer_mr.CAP_TIERS.items() if lo <= caps[t] < hi),
             "last_day": last_day, "chg_1d": change(close, 1), "chg_5d": change(close, 5),
             "rsi": s["rsi"] if s else None, "score": s["composite_score"] if s else None}
        if s is None:
            r["verdict"] = "χωρίς βαθμό: " + M._diagnose_exclusion(t, data)
        else:
            r["verdict"] = verdict({**s, "avg_volume": vol}, M.ALERT_SCORE_THRESHOLD)
        rows.append(r)
    df = pd.DataFrame(rows).sort_values("score", ascending=False, na_position="last")

    pct = lambda v: "   —  " if v is None or pd.isna(v) else f"{v:+6.1%}"     # noqa: E731
    for r in df.itertuples():
        sc = "  —" if r.score is None or pd.isna(r.score) else f"{r.score:4.1f}"
        rsi = " —" if r.rsi is None or pd.isna(r.rsi) else f"{r.rsi:3.0f}"
        print(f"  {r.ticker:6s} ${r.mcap_bn:>5,}B  t{r.tier}  RSI {rsi}  score {sc}"
              f"  1 μέρα {pct(r.chg_1d)}  5 μέρες {pct(r.chg_5d)}  → {r.verdict}")

    print("\n── Σύνοψη ──")
    kind = df["verdict"].str.replace(r"\s[\d.,]+.*$", "", regex=True)
    print(kind.value_counts().to_string())
    days = df["last_day"].dropna()
    if len(days):
        common = days.mode().iloc[0]
        late = df[df["last_day"].notna() & (df["last_day"] < common)]
        print(f"\nΤελευταία τιμή: {common}" + (f" · ΠΑΛΙΑ τιμή σε {len(late)}: {', '.join(late['ticker'])}"
                                              if len(late) else " για όλες ✓"))
    falls = df[df["chg_1d"].notna() & (df["chg_1d"] <= -0.02)]
    if len(falls):
        print(f"Έπεσαν ≥ 2% την τελευταία μέρα: {len(falls)} · "
              + ", ".join(f"{r.ticker} ({r.chg_1d:+.1%} → {r.verdict})" for r in falls.itertuples()))
    df.to_csv(OUT, index=False)
    print(f"\n→ {OUT}")


if __name__ == "__main__":
    main()
