# Κατάσταση (ενημέρωση: 2026-12-23)

| Φάση | Κατάσταση |
|---|---|
| 0 Δίχτυ ασφαλείας | ✅ merged |
| 2 Email v2 + scan log | ✅ merged· διορθώσεις (σχετικές ειδήσεις, `opt_v2`, `trade_date`) merged· διόρθωση options/ονομάτων στο `phase-2-fix2`, περιμένει merge |
| 1 Walk-forward | **FAIL** (Sharpe 0.53 vs SPY 0.84, MaxDD −30.9%)· branch `phase-1-walkforward`, περιμένει merge της αναφοράς· καμία αλλαγή config |
| 3 Insider | τοπικό archive μόνο από 2023-08: θέλει backfill/έλεγχο βάσης |
| 4a / 5a / 6 | εκκρεμούν |
| 4b / 5b | όχι πριν 2027-02-01 / 2027-06-01 |

**Golden baseline:** +8.99% annual · Sharpe 0.50 · MaxDD −22.75% · 688 trades (snapshot 20261221).

**Tests:** `python -m pytest -q` (με το anaconda Python). Γρήγορα μόνο: `-m "not slow"`.

`FORWARD_START`: δεν έχει οριστεί.
