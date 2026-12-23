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

---

## 2026-12-21 — Shadow layer (Φάση 2, χωρίς backtest)

**ΕΡΩΤΗΜΑ.** Μπορούμε να καταγράφουμε κάθε μέρα insider / options / news δίπλα
στο score, χωρίς να αλλάξει το score ή να κινδυνεύει το email;

**ΠΑΡΑΜΕΤΡΟΙ.** WORK_PLAN 2.0–2.4. Top 60 όλου του S&P 500 (απόφαση Γιώργου).
Κανένα run με αποδόσεις, άρα κανένα κριτήριο επιτυχίας στρατηγικής.

**ΝΟΥΜΕΡΑ (dry runs, προ ανοίγματος ΗΠΑ).** 60 γραμμές, 51 στήλες. Insider 52%
των γραμμών με άδειο cache, ATM IV 3% (λείπουν bid/ask), news 0% (χωρίς key).
Script ~10 λεπτά με ζεστά caches, 17.6 στο πρώτο.

**ΜΗΧΑΝΙΣΜΟΣ.** Χωρίς bid/ask το yfinance δίνει IV-placeholder (π.χ. 0.0156).
Τέτοια συμβόλαια αγνοούνται πλέον.

**ΑΠΟΦΑΣΗ.** Έτοιμο για merge. Το score δεν αλλάζει.

**ΕΠΟΜΕΝΟ.** Έλεγχος του πρώτου close run στο GitHub. Μετά Φάση 1.

---

## 2026-12-22 — Φάση 1: walk-forward εισόδου/εξόδου (ΠΡΙΝ από οποιοδήποτε run)

**ΕΡΩΤΗΜΑ.** Όταν η είσοδος και η έξοδος επιλέγονται κάθε χρονιά μόνο από τα
προηγούμενα 4 χρόνια και κρίνονται στη χρονιά που ακολουθεί, αποδίδει το σύστημα
(με realistic fills) τουλάχιστον όσο το SPY σε risk-adjusted όρους;

**ΠΑΡΑΜΕΤΡΟΙ.** Ακριβώς όπως στο `WORK_PLAN.md` §1.2 (κλειδωμένο pre-registration):
48 συνδυασμοί = εξοδοι {baseline · A_no_breakeven (atr_trail_mult 2.5, 3.5) ·
B_time_exit (20, 40, 60 trading days)} × target_atr_mult {6, 8} × signal_threshold
{6, 7} × βάρη {P0 κλειδωμένα · P1 rsi .25/bb .10/mr .30/stochrsi .10/williams .10}.
Ένα full run ο καθένας, 2011-01-01 → 2025-07-31, παγωμένο snapshot
`data_20261221.parquet` (sha256 `333c4cf5…`), ATR όπως στον σημερινό κώδικα
(μηνιαίο update). Κάθε run: `baseline_kwargs()` + `assert_single_change` με
allowed = {exit_variant, time_exit_days, atr_trail_mult, target_atr_mult,
signal_threshold, scorer_weights}. config_id c01…c48 = σειρά `itertools.product`
(exit, target, threshold, weights), δηλ. c01 = baseline.

**ΚΡΙΤΗΡΙΟ (αντιγραφή από WORK_PLAN, δεν αλλάζει).** Πάνω στην ενωμένη OOS καμπύλη
(test 2015…2024 + 2025-01→07, μηνιαία returns) PASS μόνο αν ΟΛΑ:
1. Sharpe ≥ Sharpe SPY στις ίδιες test χρονιές/ημερομηνίες
2. MaxDD ≥ −25.0%
3. Deflated Sharpe ≥ 0.90 (N=48)
4. ≥ 200 trades με είσοδο σε test χρονιές (από τον επιλεγμένο συνδυασμό κάθε χρονιάς)

**Λεπτομέρειες εφαρμογής που ΜΟΝΟ τώρα γράφονται (ΠΡΙΝ το αποτέλεσμα, δεν αλλάζουν):**
- Μηνιαίο return = `equity.pct_change()`· ανήκει στο ημερολογιακό έτος της review
  date στην οποία **τελειώνει**. Training/test έτος Y = returns που τελειώνουν στο Y
  (άρα το test 2015 περιλαμβάνει την περίοδο Δεκ-2014 → Δεκ-2015).
- Selection Sharpe = `compute_standard_metrics()['sharpe_ratio']` (στρογγυλεμένο στο 0.01)
  στην compounded καμπύλη του training. Ισοπαλία: όσοι απέχουν από το max < 0.02
  → υψηλότερο (λιγότερο αρνητικό) training MaxDD → μικρότερο config_id.
  Επιλέξιμοι: ≥ 30 trades με entry_date μέσα στο training παράθυρο.
- Κριτήριο 1: σύγκριση **μη στρογγυλεμένων** Sharpe (ίδιος τύπος: mean/std(ddof=1)·√12),
  SPY στα ίδια ακριβώς σημεία (κλείσιμο της review date κάθε μηνιαίου returns, plus
  το προηγούμενο σημείο πριν το πρώτο return).
- Κριτήριο 4: trades με entry_date μέσα στο test έτος (2025: έως 2025-07-31).
- DSR: Sharpe σε μηνιαίες μονάδες, V = δειγματική διασπορά (ddof=1) των 48
  full-period μηνιαίων Sharpe, skew/raw kurtosis και T από την ενωμένη OOS καμπύλη.
- Η μη-αποφασιστική πληροφορία «2× κόστος» υπολογίζεται **προσεγγιστικά** από τα
  trades (−0.10pp ανά trade για +5bp slippage ανά πλευρά), χωρίς νέο run.
- SPY: δεν υπάρχει στο snapshot. Θα παγώσει ξεχωριστά πριν την αξιολόγηση
  (δεν εξαρτάται από κανένα run και δεν μπορεί να επηρεάσει την επιλογή).
- Αποτυχημένο run ξανατρέχει το ΙΔΙΟ. Debug run (2019, c01) έγινε μόνο για έλεγχο του
  pipeline, δεν μετρά.

**ΝΟΥΜΕΡΑ / ΜΗΧΑΝΙΣΜΟΣ / ΑΠΟΦΑΣΗ / ΕΠΟΜΕΝΟ.** (θα συμπληρωθούν μετά τα runs, σε
επόμενο commit)

### Αποτέλεσμα Φάσης 1 (commit ΜΕΤΑ το pre-registration `d2a65f6`)

**ΝΟΥΜΕΡΑ.** 48/48 runs, κανένα αποτυχημένο ή επαναλαμβανόμενο. c01 ≡ golden (trades ίδια
ψηφίο προς ψηφίο). Ενωμένη OOS καμπύλη (127 μήνες, 2015→2025-07): Sharpe 0.53 vs SPY
0.84 · MaxDD −30.92% · DSR 0.955 · 526 trades.

**ΑΠΟΦΑΣΗ.** Κριτήρια 1 ❌, 2 ❌, 3 ✅, 4 ✅ → **FAIL**. Κανένα re-run, καμία παραλλαγή.
**ΕΠΟΜΕΝΟ.** Το MR μένει signal/email. Καμία νέα αναζήτηση στα 2011–2025 (WORK_PLAN 1.2).
Πλήρης ανάλυση: `docs/reports/phase-1.md`.

## 2026-12-23 — Φάση 2, διορθώσεις shadow layer (κανένα backtest)

**ΕΡΩΤΗΜΑ.** Είναι οι shadow τιμές καθαρές; Γιατί έλειπε το scan της 22/12;
**ΠΑΡΑΜΕΤΡΟΙ.** Branch `phase-2-fixes`· νέες εκδόσεις στηλών `opt_v2`, `rel_v1`. Score, φίλτρα, σειρά αμετάβλητα.
**ΝΟΥΜΕΡΑ.** V: 14 σχετικοί από 34 τίτλους. `opt_v2` σε snapshot με quotes (15/12): ATM IV 94% των tickers.
**ΜΗΧΑΝΙΣΜΟΣ.** Το close run της 22/12 ξεκίνησε 4 ώρες αργά (23/12 01:08 UTC) και έγραψε το scan.
**ΑΠΟΦΑΣΗ.** Μόνο καταγραφή, κανένα κριτήριο απόδοσης.
**ΕΠΟΜΕΝΟ.** Έλεγχος του πρώτου close run με τις νέες στήλες. Λεπτομέρειες: `docs/reports/phase-2-fixes.md`.
