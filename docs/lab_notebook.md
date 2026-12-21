# Lab notebook

Κάθε entry: ΕΡΩΤΗΜΑ / ΠΑΡΑΜΕΤΡΟΙ γράφονται και γίνονται commit **πριν** το run.

---

## 2026-12-21 — Golden run (Φάση 0.4)

**ΕΡΩΤΗΜΑ.** Αναπαράγεται το επίσημο baseline από το σημερινό κώδικα και ένα
παγωμένο snapshot δεδομένων;

**ΠΑΡΑΜΕΤΡΟΙ.** `baseline_kwargs()` του `config_locked.py`, καμία αλλαγή
(`assert_single_change(kw, allowed=set())`). 2011-01-01 → 2025-07-31. Snapshot:
το cache του notebook (`data/sp500_max.parquet`, χωρίς refresh).

**ΚΡΙΤΗΡΙΟ (γραμμένο στο `config_locked.py` / WORK_PLAN 0.4, δεν αλλάζει).**
annual +9.14% ±1.0 · Sharpe 0.49 ±0.05 · MaxDD −22.75% ±1.5 · trades 693 ±3%.
Εκτός ανοχών → στάση.

**ΝΟΥΜΕΡΑ.** annual +8.99% · Sharpe 0.50 · MaxDD −22.75% · 688 trades. Όλα εντός
ανοχών. Snapshot sha256 `333c4cf5…`.

**ΜΗΧΑΝΙΣΜΟΣ.** 171 από τα 180 `stop_breakeven` εκτελούνται την πρώτη μέρα μετά
το guard (160 με Open κάτω από την είσοδο). Π.χ. JPM 2022-03-01 στα 125.12, έξοδος
2022-03-16 στο Open 120.44 (−3.79%).

**ΑΠΟΦΑΣΗ.** Golden δεκτό.

**ΕΠΟΜΕΝΟ.** Φάση 2. Πριν τη Φάση 1: απόφαση για ATR re-score και daily equity
(βλ. `docs/reports/phase-0.md`).
