# Κατάσταση (ενημέρωση: 2026-12-22)

| Φάση | Κατάσταση |
|---|---|
| 0 Δίχτυ ασφαλείας | ✅ merged |
| 2 Email v2 + scan log | έτοιμη στο `phase-2-shadow-scan-log`, περιμένει merge· θέλει secret `FINNHUB_API_KEY` και έλεγχο του πρώτου close run |
| 1 Walk-forward | **FAIL** (Sharpe 0.53 vs SPY 0.84, MaxDD −30.9%)· branch `phase-1-walkforward`, περιμένει merge της αναφοράς· καμία αλλαγή config |
| 3 Insider | τοπικό archive μόνο από 2023-08: θέλει backfill/έλεγχο βάσης |
| 4a / 5a / 6 | εκκρεμούν |
| 4b / 5b | όχι πριν 2027-02-01 / 2027-06-01 |

**Golden baseline:** +8.99% annual · Sharpe 0.50 · MaxDD −22.75% · 688 trades (snapshot 20261221).

**Tests:** `python -m pytest -q` (με το anaconda Python). Γρήγορα μόνο: `-m "not slow"`.

`FORWARD_START`: δεν έχει οριστεί.
