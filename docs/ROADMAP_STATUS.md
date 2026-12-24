# Κατάσταση (ενημέρωση: 2026-12-24)

| Φάση | Κατάσταση |
|---|---|
| 0 Δίχτυ ασφαλείας | ✅ merged |
| 2 Email v2 + scan log | ✅ merged, μαζί με τις διορθώσεις (`phase-2-fix2`) |
| 1 Walk-forward | **FAIL** (Sharpe 0.53 vs SPY 0.84, MaxDD −30.9%)· η αναφορά έγινε merge· καμία αλλαγή config |
| 2b Forward log εξόδων | ✅ merged· αξιολόγηση 12 μήνες μετά το `FORWARD_START` |
| 3 Insider | 3.0: **σταμάτησε** στην πύλη κάλυψης (0% πριν το 2018)· θέλει backfill |
| 4a Options features | ✅ (IV χρήσιμη σε ~68 από 88 ημέρες) |
| 5a News tags | ✅ |
| 6 Hygiene | ✅ εκτός από config hash στο `claude_log.jsonl` |
| 4b / 5b | όχι πριν 2027-02-01 / 2027-06-01 |

**Golden baseline:** +8.99% annual · Sharpe 0.50 · MaxDD −22.75% · 688 trades (snapshot 20261221).

**Tests:** `python -m pytest -q` (με το anaconda Python). Γρήγορα μόνο: `-m "not slow"`.

`FORWARD_START`: το πρώτο close run μετά το merge της Φ2b (πεδίο `forward_start` στο `logs/forward/*/state.json`)· να γραφτεί εδώ.
