# WORK_PLAN — Ολοκλήρωση του Mean-Reversion Scanner με Claude Code

> **Κλειδωμένο έγγραφο.** Το Claude Code δεν το αλλάζει (deny στο settings).
> Περιέχει τα **pre-registered κριτήρια** όλων των πειραμάτων. Τα κριτήρια
> γράφτηκαν **πριν** τρέξει οποιοδήποτε από αυτά τα πειράματα (Δεκ 2026).
> Μόνο ο Γιώργος μπορεί να τα αλλάξει, και μόνο **πριν** ξεκινήσει η φάση.
>
> Διάβασε πρώτα το `CLAUDE.md`. Κάνε **μία φάση ανά session** και σταμάτα.

---

## Πού βρισκόμαστε (Δεκ 2026) — το απαραίτητο context

- Υποδομή σχεδόν πλήρης: scoring (Φ1), risk management (Φ3), regime (Φ4),
  στατιστική επικύρωση (Φ6), daily email `mega_cap_alert.py` με σχολιασμό
  Claude (`claude_review.py`, prompt v1, log `logs/claude_log.jsonl`).
- **Επίσημο baseline** (realistic stop fills): annual **+9.14%**, Sharpe **0.49**,
  MaxDD **−22.75%**, **693** trades, 2011-01 → 2025-07. Κάτω από το SPY.
- **Διάγνωση:** το πρόβλημα είναι οι **έξοδοι**, όχι η επιλογή μετοχών.
  - `target_2` (72 trades) + `score_deterioration` (40) = 16% των trades,
    παράγουν ~193% του συνολικού pnl.
  - `stop_breakeven`: 180 trades, μέσο −3.37% (ήταν −0.05% χωρίς realistic fills).
  - `stop_trail`: 305 trades, μέσο +1.62%, median −0.04%. Το trailing
    (`peak − 2.5·ATR`) δεν πέφτει ποτέ κάτω από την είσοδο λόγω `max(trail, entry)`
    και ενεργοποιείται στο +1·ATR, άρα στην πράξη είναι **δεύτερο breakeven stop**.
  - Τα stops στην τιμή εισόδου (485/693 trades) εξηγούν ~95% του κόστους
    των realistic fills (gap κάτω από το stop → fill στο Open).
  - Residual-reversal A/B (Οκτ 2026): πολύ διαφορετικές επιλογές μετοχών
    (43% overlap), σχεδόν ίδιο αποτέλεσμα → η είσοδος δεν είναι το bottleneck.
- Απορριφθέντα (ΜΗΝ τα ξαναπροτείνεις): portfolio drawdown circuit breaker,
  max exposure cap, equity-curve sizing, plain `regime` entry-block,
  residual reversal, sector-RS diagnostic, market-cap filter με σημερινά caps.
- Δεδομένα που μαζεύονται από Αύγουστο 2026: options chains (ημερήσια,
  τοπικό archive στο `OPTIONS_ARCHIVE_FOLDER`), news archive, insider
  transactions (Form 4, Postgres μέσω `trading-shared-data`, υπάρχει
  `backfill_insider_transactions_history.py`).

### Αποτελέσματα μέχρι τώρα (ενημέρωση 22 Δεκ 2026)
- **Φ0 ✅:** golden +8.99% / Sharpe 0.50 / MaxDD −22.75% / 688 trades
  (snapshot `data_20261221`). 22 tests. Εύρημα: 171/180 `stop_breakeven`
  γίνονται την πρώτη μέρα μετά το guard (στην ουσία «αν είσαι κάτω τη 15η μέρα, πούλα»).
- **Φ1 ✅ FAIL:** walk-forward 48 συνδυασμών, ενωμένη OOS 2015→2025-07:
  Sharpe 0.53 vs SPY 0.84, MaxDD −30.9%, DSR 0.955, 526 trades. 6 διαφορετικοί
  συνδυασμοί σε 11 folds (καμία σταθερή επιλογή). Η χρονική έξοδος (B)
  επιλέχθηκε 8/11 και έχει το υψηλότερο full-period Sharpe (έως 0.63), αλλά
  **όλοι** οι συνδυασμοί χάνουν στο 2023–2025 (regime συγκέντρωσης mega-cap).
  Κερδίζει το SPY σε 2015, 2018, 2020, 2022 (+15% vs −8%).
  Συνέπεια: καμία νέα αναζήτηση εισόδου/εξόδου στο 2011–2025. Νέες δοκιμές
  μόνο με νέες μεταβλητές (Φ3) ή νέα δεδομένα (Φ2b).
- Γνωστά bias προς τα πάνω (δεν διορθώθηκαν, Tier 0): score_deterioration
  fill στο ίδιο close · survivorship (δεδομένα για 652/844 tickers).

---

## Σειρά φάσεων και πύλες

```
Φ0 Δίχτυ ασφαλείας ──► Φ1 Walk-forward είσοδος/έξοδος ──┬─ PASS ─► Φ1.5 υιοθέτηση (Γιώργος)
                                                        └─ FAIL ─► MR μένει signal/email,
                                                                   όχι νέο tuning στο 2011–2025
Φ2 Email v2 + scan log  (ανεξάρτητη, μετά τη Φ0)
Φ2b Forward log εξόδων (baseline, B20, B40) από το merge και μετά
Φ3 Insider: 3a event study · 3b διάγνωση στα golden trades · 3c backtest A/B (2 arms)
Φ4 Options: 4a features τώρα · 4b ανάλυση ΟΧΙ πριν 2027-02-01
Φ5 News tags: 5a τώρα · 5b ανάλυση ΟΧΙ πριν 2027-06-01
Φ6 Production hygiene (οποτεδήποτε μετά τη Φ2)
```

Προτεινόμενη σειρά sessions: **0 ✅ → 2 → 1 ✅ (FAIL) → 2b → 3 → 4a → 5a → 6 → (Φεβ) 4b → (Ιούν) 5b → (+12 μήνες) 2b.4**.
Η Φ2 (shadow layer) μπαίνει **πριν** τη Φ1, γιατί κάθε μέρα χωρίς καταγραφή
χάνεται οριστικά, ενώ τα backtests μπορούν να περιμένουν. Η Φ2 δεν αγγίζει
score, config ή backtester, οπότε δεν επηρεάζει τη Φ1.

---

## ΦΑΣΗ 0 — Δίχτυ ασφαλείας (καμία έρευνα, κανένα νέο αποτέλεσμα)

**Στόχος:** πριν αλλάξει οτιδήποτε, να υπάρχουν tests που πιάνουν αυτόματα
(α) αλλαγή συμπεριφοράς, (β) look-ahead, (γ) διαρροή στο OOS, (δ) config drift.

0.1 **Περιβάλλον.** Έλεγξε Python path, `import backtester, scorer_mr,
    backtest_metrics, statistical_validation`, εκδόσεις pandas/numpy,
    ότι υπάρχει `pytest` (αν όχι: σταμάτα και ρώτα). `git status` καθαρό.

0.2 **Επαλήθευση config.** Διάβασε (read-only) τα cells #2, #3, #12 του
    `MRScript_Full.ipynb` και σύγκρινε **κάθε** τιμή με το `config_locked.py`
    (βάρη, periods, rsi_max, min_avg_volume, signal_threshold, target_atr_mult,
    guard_days, hard_floor_atr, trail_trigger_atr, atr_trail_mult,
    exit_score_threshold, max_hold_days, top_n, capital, start date).
    Γράψε πίνακα «notebook / config_locked / ίδιο;». **Οποιαδήποτε διαφορά →
    σταμάτα.** (Σημ.: το `BACKTEST_END` του notebook είναι 2026-06-01· το
    `config_locked` το κόβει σκόπιμα στο 2025-07-31. Αυτή η διαφορά είναι αναμενόμενη.)

0.3 **Φόρτωση δεδομένων.** Βρες πώς το notebook φορτώνει `data` και
    `membership` (`membership_local.get_membership_table_local()`) και γράψε
    `experiments/common.py` με `load_data()` / `load_membership()` που κάνουν
    **ακριβώς** το ίδιο (ίδιο universe, ίδιο `DATA_PERIOD="max"`, ίδιο cache).
    Μετά αποθήκευσε **παγωμένο snapshot**:
    `experiments/output/frozen/data_<YYYYMMDD>.parquet` + `membership_<YYYYMMDD>.parquet`
    + `frozen_manifest.json` (ημερομηνία, shape, εύρος ημερομηνιών, sha256).
    Όλα τα πειράματα των Φ1/Φ3 τρέχουν πάνω στο **ίδιο** snapshot, για να μη
    μπερδεύεται αλλαγή κώδικα με αλλαγή δεδομένων.

0.4 **Golden run.** `run_backtest(**baseline_kwargs(data, membership))` στο
    snapshot. Αποθήκευσε `tests/golden/trades.csv`, `tests/golden/metrics.json`,
    `tests/golden/manifest.json` (snapshot sha256, git commit, ημερομηνία).
    Σύγκρινε με `EXPECTED_BASELINE` μέσα στις `BASELINE_TOLERANCE`.
    Εκτός ανοχών → **σταμάτα** και γράψε ποια μετρική και πόσο.
    Γράψε επίσης breakdown ανά `exit_reason` (count, mean, median pnl_pct)
    και σύγκρινέ το με τα νούμερα της διάγνωσης πιο πάνω.

0.5 **Tests** (`tests/`, pytest, marker `slow` για όσα τρέχουν full backtest):
  - `test_config_locked.py`: `baseline_kwargs()` έχει 6.0/6.0/realistic=True·
    `assert_single_change` πετάει σε drift και σε `end_date >= OOS_START`.
  - `test_defaults_unchanged.py` (slow): baseline στο snapshot → trades
    **ακριβώς ίσα** με `tests/golden/trades.csv` (`assert_frame_equal`, χωρίς ανοχή).
  - `test_no_lookahead.py`: **future poisoning**. Για 3 cutoffs T
    (π.χ. 2015-06-30, 2020-03-31, 2023-09-29): αντίγραφο των δεδομένων όπου
    όλες οι γραμμές μετά το T αντικαθίστανται με θόρυβο (τιμές × τυχαίο
    παράγοντα 0.5–1.5, volume ανακατεμένο). Τρέξε baseline και στα δύο με
    `end_date = T + 3 μήνες`. Όλες οι αποφάσεις (entries, exits, scores)
    με ημερομηνία ≤ T πρέπει να είναι **ίδιες**. Για γρήγορο τρέξιμο
    χρησιμοποίησε υποσύνολο 80 tickers και παράθυρο 12 μηνών πριν το T.
    Γράψε επίσης `experiments/asof.py` με `asof_join(features, decisions)`
    που απαιτεί στήλη `available_at` και κάνει join μόνο με
    `available_at < decision_timestamp`, και ένα test γι' αυτό.
  - `test_oos_guard.py`: σκανάρει `experiments/**/*.py`: κανένα import του
    `out_of_sample`, κανένα string ημερομηνίας ≥ `2025-08-01` σε `end_date`.
  - `test_protected_files.py`: `git diff --name-only main...HEAD` δεν περιέχει
    κανένα Tier 0 αρχείο (λίστα από `CLAUDE.md` §2).

0.6 Δημιούργησε `docs/lab_notebook.md` (πρώτο entry: golden run),
    `docs/ROADMAP_STATUS.md` (σύντομη κατάσταση, ενημερώνεται σε κάθε φάση),
    `docs/reports/phase-0.md`. Πρόσθεσε `experiments/output/` στο `.gitignore`.

**Πύλη:** ο Γιώργος επιβεβαιώνει τον πίνακα του 0.2 και τα golden νούμερα, κάνει merge.

---

## ΦΑΣΗ 1 — Walk-forward επανασχεδιασμός εισόδου/εξόδου (η αποφασιστική φάση)

**Ερώτημα:** όταν η είσοδος και η έξοδος επιλέγονται κάθε χρονιά μόνο από τα
προηγούμενα χρόνια, αποδίδει το σύστημα στις χρονιές που ακολουθούν τουλάχιστον
όσο το SPY σε risk-adjusted όρους, με realistic fills;

### 1.1 Υλοποίηση στο `backtester.py` (Tier 1, μόνο opt-in)

Νέα παράμετρος στο `run_backtest()` και στο `_check_exit_daily()`:
`exit_variant: str = "baseline"` και `time_exit_days: int = 40`.
Με `"baseline"` η συμπεριφορά μένει **byte-identical** (το `test_defaults_unchanged` το αποδεικνύει).
Μη έγκυρη τιμή → `ValueError`.

Κοινά σε όλες τις παραλλαγές (δεν αλλάζουν): `target_2` (`target_atr_mult=6.0`),
`score_deterioration` στο monthly re-score (`exit_score_threshold=5.0`),
`max_hold_days=365`, `hard_floor = entry − hard_floor_atr·ATR_entry` (3.0),
`realistic_stop_fills=True`, slippage, commissions.
**ATR:** ακριβώς όπως στον σημερινό κώδικα, δηλαδή ενημερώνεται σε κάθε μηνιαίο
re-score και μετακινεί τα επίπεδα (εύρημα Φάσης 0). Οι νέες παραλλαγές
χρησιμοποιούν το **ίδιο** ATR με το baseline. Το «ATR σταθερό από την είσοδο»
είναι ξεχωριστή μεταβλητή και **δεν** δοκιμάζεται σε αυτή τη φάση.

**`"A_no_breakeven"`** — καμία φάση breakeven, trailing χωρίς floor στην είσοδο:
```
αν days_held < guard_days:                        stop = hard_floor           ("stop_guard")
αλλιώς αν peak >= entry + trail_trigger_atr·ATR:  stop = max(hard_floor,
                                                       peak − atr_trail_mult·ATR)  ("stop_trail")
αλλιώς:                                           stop = hard_floor           ("stop_floor")
```
(Η μόνη διαφορά από το baseline: λείπει το `max(·, entry)` και η φάση breakeven.
 `days_held` μετριέται όπως σήμερα, σε ημερολογιακές μέρες.)

**`"B_time_exit"`** — μόνο catastrophe stop + χρονική έξοδος, κανένα trailing:
```
stop = hard_floor σε όλη τη διάρκεια                                          ("stop_floor")
αν trading_days_held >= time_exit_days και καμία άλλη έξοδος:
    έξοδος στο Close εκείνης της μέρας (με slippage)                           ("time_exit")
```
`trading_days_held` = πλήθος γραμμών του index του ticker από την ημέρα
εισόδου (εξαιρείται) έως σήμερα (περιλαμβάνεται), **σωστά και ανάμεσα σε
review periods**. Γράψε unit test με synthetic δεδομένα που το επιβεβαιώνει
(έξοδος ακριβώς στη 40ή trading day, και όχι νωρίτερα σε μια θέση που
διασχίζει δύο review dates).

Οι τιμές του `time_exit_days` που δοκιμάζονται ορίζονται στο πλέγμα του 1.2.

Unit tests για κάθε παραλλαγή σε synthetic δεδομένα (ένα σενάριο ανά exit
reason). Το `test_no_lookahead` να τρέχει και για τις δύο νέες παραλλαγές.

### 1.2 Walk-forward αναζήτηση εισόδου/εξόδου (ΚΛΕΙΔΩΜΕΝΟ pre-registration)

**Ιδέα:** δοκιμάζουμε πολλούς συνδυασμούς, αλλά σε κάθε χρονιά επιλέγουμε
τον «καλύτερο» **μόνο από τα προηγούμενα χρόνια** και τον κρίνουμε στη
χρονιά που ακολουθεί, χωρίς να τον αλλάξουμε. Το αποτέλεσμα κρίνεται μόνο
από τις χρονιές δοκιμής, που η επιλογή δεν είδε ποτέ.

**Πλέγμα (48 συνδυασμοί, σταθερό, κανένας άλλος):**

| Διάσταση | Τιμές |
|---|---|
| Έξοδος (6) | `baseline` · `A_no_breakeven` με `atr_trail_mult` ∈ {2.5, 3.5} · `B_time_exit` με `time_exit_days` ∈ {20, 40, 60} |
| `target_atr_mult` (2) | 6.0, 8.0 |
| `signal_threshold` (2) | 6.0, 7.0 |
| Βάρη (2) | **P0** κλειδωμένα (rsi .30, bb .20, mr .15, stochrsi .10, williams .10) · **P1** «z-score βαρύτερο» (rsi .25, bb .10, mr .30, stochrsi .10, williams .10) |

Σκεπτικό του P1 (γράφεται πριν το αποτέλεσμα): το z-score είναι το μόνο
ανεξάρτητο layer (r ≤ 0.34) και το Bollinger %B ο κόμβος της συσχέτισης
(Φάση 1.6). Οι περίοδοι των δεικτών, το `hard_floor_atr=3.0`, το `guard_days=15`
και όλα τα υπόλοιπα μένουν όπως στο `config_locked`.
`assert_single_change(kw, allowed={"exit_variant", "time_exit_days",
"atr_trail_mult", "target_atr_mult", "signal_threshold", "scorer_weights"})`,
και επιπλέον έλεγχος ότι το `scorer_weights` είναι ακριβώς P0 ή P1.

**Εκτέλεση:**
1. Για κάθε έναν από τους 48 συνδυασμούς: **ένα** full run 2011-01-01 → 2025-07-31
   στο παγωμένο snapshot. Αποθήκευση της equity curve (μηνιαία, όπως την επιστρέφει το `run_backtest()`) και των trades σε
   `experiments/output/wf/<config_id>/`. Τα runs μπορούν να τρέξουν στο παρασκήνιο
   όλη τη νύχτα· αν κάποιο αποτύχει, ξανατρέχει **το ίδιο**, χωρίς αλλαγή.
2. **Folds:** training = 4 ημερολογιακά έτη, test = το επόμενο έτος, κυλιόμενα.
   Test χρονιές 2015, 2016, …, 2024 και 2025-01-01 → 2025-07-31
   (training 2011–2014 → test 2015, …, training 2021–2024 → test 2025).
3. Σε κάθε fold επιλέγεται ο συνδυασμός με το **υψηλότερο Sharpe στα μηνιαία
   returns του training παραθύρου** (48 παρατηρήσεις), ανάμεσα σε όσους έχουν ≥ 30 trades με
   είσοδο μέσα στο training παράθυρο. Ισοπαλία (διαφορά < 0.02) → μικρότερο MaxDD
   στο training, μετά μικρότερο config_id.
4. **Ενωμένη OOS καμπύλη:** για κάθε test χρονιά παίρνουμε τα μηνιαία returns της
   equity curve του επιλεγμένου συνδυασμού σε εκείνη τη χρονιά, και τα ενώνουμε.
   *Γνωστή προσέγγιση (γράφεται στην αναφορά):* ο επιλεγμένος συνδυασμός
   «κληρονομεί» τις θέσεις που είχε ανοιχτές από την προηγούμενη χρονιά στο δικό
   του run· δεν προσομοιώνεται αλλαγή χαρτοφυλακίου στην αλλαγή χρονιάς.
4b. **Συχνότητα μετρήσεων (εύρημα Φάσης 0):** ο backtester δίνει μόνο **μηνιαία**
   equity curve. Όλες οι μετρικές της Φ1 (Sharpe, MaxDD, DSR) υπολογίζονται σε
   μηνιαία returns με `compute_standard_metrics()`, όπως και το επίσημο baseline
   (0.49 / −22.75%), οπότε τα νούμερα συγκρίνονται άμεσα. Το SPY μετριέται στα
   ίδια μηνιαία σημεία. Γνωστός περιορισμός (γράφεται στην αναφορά): το μηνιαίο
   MaxDD υποεκτιμά τις πτώσεις μέσα στον μήνα. **Δεν** προστίθεται daily equity
   curve στον backtester σε αυτή τη φάση.
5. **Deflated Sharpe Ratio** (Bailey & López de Prado, 2014): νέο
   `experiments/dsr.py` με unit test πάνω σε γνωστό αριθμητικό παράδειγμα.
   Αριθμός δοκιμών N = 48· διασπορά των Sharpe ανάμεσα στους 48 full-period
   Sharpe· skew και kurtosis από την ενωμένη OOS καμπύλη· T = πλήθος μηνιαίων
   OOS παρατηρήσεων (~127).

**Η στρατηγική ΠΕΡΝΑΕΙ μόνο αν ισχύουν όλα, πάνω στην ενωμένη OOS καμπύλη:**
1. Sharpe **≥ Sharpe του SPY** στις ίδιες ακριβώς test χρονιές (buy & hold, μηνιαία returns, ίδια ημερομηνία κλεισίματος μήνα)
2. MaxDD **≥ −25.0%**
3. Deflated Sharpe: πιθανότητα το πραγματικό Sharpe να είναι > 0, **≥ 0.90**
4. **≥ 200** trades με είσοδο μέσα σε test χρονιές (από τον επιλεγμένο συνδυασμό κάθε χρονιάς)

**Αν περάσει:** υποψήφιο τελικό config = ο συνδυασμός με το υψηλότερο Sharpe σε
**όλο** το 2011-01 → 2025-07 (ίδιος κανόνας επιλογής, ένα «fold» με όλα τα
δεδομένα). Από εκεί και πέρα μόνο forward validation.

**Αν δεν περάσει:** το MR **συνεχίζει** ως daily email signal με τον δικό σου
έλεγχο, demo/forward log, component για μελλοντικό allocator και methodology
showcase. Αυτό που σταματά: (α) η παρουσίαση του backtest ως απόδειξη edge σε
πελάτες, και (β) νέα αναζήτηση παραμέτρων πάνω στα δεδομένα 2011–2025. Ένας
νέος γύρος αναζήτησης γίνεται μόνο με **νέα δεδομένα** (forward log, τουλάχιστον
12 μήνες από το `FORWARD_START`) και νέο pre-registration από τον Γιώργο.

**Μη αποφασιστικά** (γράφονται για πληροφόρηση, δεν αλλάζουν την απόφαση):
- πίνακας ποιος συνδυασμός επιλέχθηκε σε κάθε fold. Αν αλλάζει σχεδόν κάθε χρονιά,
  αυτό είναι σημάδι θορύβου και γράφεται ρητά
- OOS Sharpe ανά test χρονιά, δίπλα στο SPY
- heatmap των 48 full-period Sharpe (είναι η κορυφή «οροπέδιο» ή μεμονωμένη αιχμή;)
- breakdown ανά exit_reason για τον τελικό συνδυασμό
- 2× κόστος για τον τελικό συνδυασμό
- t χωρίς τα top-10 winning trades για τον τελικό συνδυασμό

### 1.3 Αναφορά
`docs/reports/phase-1.md`. Αν PASS: πρόσθεσε `docs/reports/phase-1-proposed-config.md`
με το **ακριβές diff** που θα έκανε ο Γιώργος στο `config_locked.py`
(νέα `EXPECTED_BASELINE`, νέες τιμές). **Μην το εφαρμόσεις.**

### Φ1.5 — Υιοθέτηση (μόνο αν PASS, μετά το merge του Γιώργου)
Ο Γιώργος ενημερώνει χειροκίνητα το `config_locked.py`. Μετά, σε νέα session:
νέο golden (στο ίδιο snapshot), ενημέρωση `mega_cap_alert.py` ώστε τα
stop/target που δείχνει το email να αντιστοιχούν στην υιοθετημένη παραλλαγή,
και ενημέρωση του `update_portfolio_tracker.py` αν εφαρμόζει εξόδους.
**Forward validation μόνο:** το παράθυρο 2025-08 → σήμερα δεν ξανατρέχει.
Η ημερομηνία του merge γράφεται ως `FORWARD_START` στο `docs/ROADMAP_STATUS.md`.

---

## ΦΑΣΗ 2 — Shadow layer: scan log με insider/news/options + email v2

Δεν αγγίζει score ή backtest. Ανεξάρτητη από τη Φ1 και γίνεται **πριν** από αυτή.

**Κανόνας shadow (ισχύει για όλη τη φάση):** οι shadow στήλες **καταγράφονται,
δεν χρησιμοποιούνται**. Δεν μπαίνουν στο composite score, δεν φιλτράρουν picks,
δεν αλλάζουν τη σειρά του email. Στο email εμφανίζονται σε ξεχωριστή ενότητα
με τίτλο «Shadow — μόνο παρατήρηση». Οποιαδήποτε στατιστική σύνδεση με
αποδόσεις γίνεται μόνο στις πύλες των Φ3/Φ4b/Φ5b.

**Προϋπόθεση μόνο για το 2.3 (prompt v2):** το prompt v1 έχει τουλάχιστον
10 trading days στο `logs/claude_log.jsonl`. Αν όχι, κάνε τα 2.1/2.1b/2.2/2.4
και άφησε το 2.3 για επόμενη session. Το scan log **δεν περιμένει**.

2.0 **Έκδοση `trading-shared-data` (εύρημα Φάσης 0).** Τοπικά είναι 0.1.21, το
    `requirements.txt` (και άρα το GitHub Actions) έχει 0.1.31. Σύγκρινε read-only
    τις δύο εκδόσεις (π.χ. `git diff v0.1.21 v0.1.31` στο repo της βιβλιοθήκης ή
    `pip download` σε προσωρινό φάκελο, **χωρίς** εγκατάσταση) για τα `signals`,
    `data_engine`, `regime_detector`, `options_scanner`. Γράψε στην αναφορά αν
    αλλάζει ο υπολογισμός κάποιου δείκτη. Αν αλλάζει, σταμάτα: το live email και
    το backtest θα υπολόγιζαν διαφορετικά scores και ο Γιώργος αποφασίζει.
    Αν δεν αλλάζει, συνέχισε χωρίς αναβάθμιση.

2.1 **Scan log με shadow στήλες (roadmap 7.4, το πιο πολύτιμο για forward validation).**
    Το run του **close** του `mega_cap_alert.py` γράφει
    `logs/scans/<YYYY-MM-DD>_close.csv.gz` για τα **top 60** tickers του scan
    (όχι μόνο όσα μπαίνουν στο email). Στήλες:
    - *Core:* timestamp, ticker, composite score, κάθε sub-score, close, ATR,
      tier, sector, config hash (sha256 του `LOCKED_SCORER` + version).
    - *Shadow insider* (`shadow_ins_*`, schema `ins_v1`): αγορές με
      `transaction_code == "P"` τις τελευταίες 90 μέρες (πλήθος, distinct
      insiders, $ αξία), πωλήσεις 90 ημερών ($ αξία), και η σημαία
      `insider_cluster_buy` με τον κλειδωμένο ορισμό της Φ3. Με βάση το
      `filing_date`. Πηγή: Postgres μέσω `trading-shared-data` αν το secret
      υπάρχει στο Actions, αλλιώς live από SEC (`fetch_form4_index` + XML,
      τήρηση του rate limit).
    - *Shadow options* (`shadow_opt_*`, schema `opt_v1`, live yfinance):
      ATM IV της πλησιέστερης λήξης ≥ 7 ημερών, implied move, PCR OI,
      PCR volume, skew proxy (IV put ~5% OTM − IV call ~5% OTM),
      IV − realized vol 20d. Ίδιοι ορισμοί με το `options_features.py` της
      Φ4a, για να συγκρίνονται.
    - *Shadow news* (`shadow_news_*`, schema `tags_v1`): πλήθος τίτλων
      7 ημερών και counts ανά tag (κανόνες της Φ5a· αν η Φ5a δεν έχει γίνει
      ακόμα, γράψε τους κανόνες εδώ και η Φ5a απλώς τους εφαρμόζει αναδρομικά).
    Κάθε shadow πηγή είναι **non-fatal** (`NaN` + στήλη `shadow_errors`).
    Commit back από το workflow (ίδιος μηχανισμός με το `claude_log.jsonl`).
    Έλεγξε ότι το job μένει μέσα στο timeout με 60 tickers· αν όχι,
    κατέβασε στα top 30 και γράψ' το στην αναφορά.

2.1b **Μηνιαία εικόνα shadow** (`experiments/shadow_monitor.py`): markdown στο
    `docs/shadow/<YYYY-MM>.md` με κάλυψη (% tickers με τιμή ανά πηγή), κατανομές
    και χρονοσειρές των shadow στηλών (median skew, πλήθος cluster buys,
    news volume ανά tag). **Καμία** σύνδεση με αποδόσεις πριν τις πύλες.

2.2 **Context για τα tickers του email** (μόνο αυτά, ≤ 10 tickers ανά run).
    Επαναχρησιμοποιεί τις shadow τιμές του 2.1 (καμία δεύτερη κλήση) και
    προσθέτει τους τίτλους των news:
  - *Options* (live μέσω `trading-shared-data` / yfinance, γιατί το τοπικό
    archive δεν υπάρχει στο GitHub Actions): ATM IV της πλησιέστερης λήξης
    ≥ 7 ημέρες, implied move έως τη λήξη, PCR OI, skew proxy = IV put
    ~5% OTM − IV call ~5% OTM.
  - *News*: έως 8 τίτλοι των τελευταίων 7 ημερών (ημερομηνία, πηγή, τίτλος).
    Βρες αν το news archive είναι προσβάσιμο από το Actions· αλλιώς live
    fetch με τον υπάρχοντα `news_scanner`.
  - *Insider*: τελευταίες 90 μέρες, αγορές `transaction_code == "P"`
    (πλήθος, distinct insiders, $ αξία) και πωλήσεις χωριστά με ένδειξη
    «θορυβώδες».
  - Κάθε πηγή είναι **non-fatal**: αν αποτύχει, το πεδίο γράφει `N/A` και
    το email φεύγει κανονικά. Σύνολο χρόνου εντός του timeout του job.

2.3 **Prompt v2.** Νέο `prompts/claude_prompt_v2.md` (το v1 μένει αμετάβλητο).
    Οδηγία στο prompt: τα options/news/insider είναι **context, όχι σήμα**·
    skew χωρίς ιστορικό baseline είναι περιγραφικό· οι insider πωλήσεις
    είναι θορυβώδεις. `PROMPT_VERSION = "v2"`. Το log γράφει και τις **raw
    τιμές** του context (γίνονται δεδομένα για τις Φ4/Φ5).

2.4 **Dry run.** Αν δεν υπάρχει, πρόσθεσε `--dry-run` στο `mega_cap_alert.py`
    (τυπώνει το email, δεν στέλνει, δεν γράφει log). Τρέξε το τοπικά,
    βάλε δείγμα του output στην αναφορά. Το workflow YAML αλλάζει μόνο αν
    χρειάζεται για το commit των `logs/scans/` (ask permission).

---

## ΦΑΣΗ 2b — Forward log εξόδων (νέα δεδομένα, μετά το merge της Φ2)

**Γιατί:** η Φ1 έδειξε ότι η χρονική έξοδος έχει καλύτερο Sharpe σε όλη την
περίοδο, αλλά το walk-forward δεν απέδειξε ότι νικά το SPY. Περαιτέρω δοκιμές
στο 2011–2025 απαγορεύονται. Ο μόνος νόμιμος δρόμος είναι **νέα δεδομένα**:
καταγραφή από σήμερα, πριν από κάθε αποτέλεσμα.

2b.1 Νέο `experiments/forward_paper.py`: εικονικά χαρτοφυλάκια (paper, χωρίς
     χρήματα) που ξεκινούν **ταυτόχρονα** από το `FORWARD_START` (ημερομηνία
     του merge της Φ2b, γράφεται στο `docs/ROADMAP_STATUS.md`), με κεφάλαιο
     10,000 το καθένα:
     - `fwd_baseline`: το κλειδωμένο config, όπως είναι
     - `fwd_B20`: ίδιο, με `exit_variant="B_time_exit"`, `time_exit_days=20`
     - `fwd_B40`: ίδιο, με `exit_variant="B_time_exit"`, `time_exit_days=40`
     Universe και scores από το ίδιο scan του close (Φ2, όλος ο S&P 500).
     Είσοδοι στο πρώτο trading day κάθε μήνα (ίδια cadence με το backtest),
     fill στο Open της επόμενης μέρας, έξοδοι ελέγχονται κάθε μέρα με το
     `_check_exit_daily` του `backtester.py` (import, όχι αντιγραφή κώδικα),
     `realistic_stop_fills=True`, ίδια κόστη.
2b.2 Αποθήκευση στο `logs/forward/<variant>/` (state JSON, trades CSV,
     equity CSV), commit back από το workflow. Idempotent: το ίδιο run δύο
     φορές την ίδια μέρα δεν αλλάζει τίποτα. Unit test με synthetic δεδομένα
     (σωστή cadence, σωστή χρονική έξοδος, idempotency).
2b.3 Μία γραμμή στο email (ενότητα Shadow): equity των τριών και του SPY από
     το `FORWARD_START`. **Μόνο παρατήρηση.**
2b.4 **Pre-registered αξιολόγηση: ΟΧΙ πριν από 12 μήνες από το `FORWARD_START`.**
     Τότε: Sharpe, MaxDD, απόδοση των τριών vs SPY, με τα caveats του μικρού
     δείγματος. Οποιαδήποτε υιοθέτηση θέλει νέο pre-registration από τον Γιώργο.
     Μέχρι τότε, καμία αλλαγή config με βάση το forward log.

---

## ΦΑΣΗ 3 — Insider transactions (event study + backtest)

**Γιατί επιτρέπεται backtest στο 2011–2025 μετά το FAIL της Φ1:** τα insider
δεδομένα είναι **νέα μεταβλητή** που δεν έχει δοκιμαστεί ποτέ σε αυτά τα
δεδομένα, με ορισμούς κλειδωμένους εδώ, πριν από κάθε αποτέλεσμα. Δεν γίνεται
καμία αναζήτηση παραμέτρων. Το τεστ μετράει ως **2 νέες δοκιμές** (δύο arms)
και γράφεται έτσι στην αναφορά.

3.0 **Κάλυψη δεδομένων (read-only).** Πηγή: `data_local/insider_transactions/`
    ή Postgres μέσω `trading-shared-data` (μόνο read-only queries). Πίνακας ανά
    έτος 2011–2025: πλήθος Form 4 γραμμών, tickers με δεδομένα, % των
    point-in-time S&P members που καλύπτονται, % των **trades του golden** που
    έχουν κάλυψη. Το universe των ~768 CIK προέρχεται από το **σημερινό**
    fundamentals universe → εταιρείες που έφυγαν νωρίς λείπουν (survivorship).
    Αν η κάλυψη των golden trades πριν το 2018 είναι < 70% ή το backfill δεν
    έχει φτάσει το 2011: **σταμάτα** και ρώτα τον Γιώργο αν θα τρέξει το
    `backfill_insider_transactions_history.py` (κρατάει ώρες λόγω SEC rate
    limit). Μην αλλάξεις schema ή shared library.

**Ορισμοί features (ΚΛΕΙΔΩΜΕΝΟΙ, καμία άλλη παραλλαγή):**
Παράθυρο: 90 ημερολογιακές μέρες πριν το d. Μόνο insiders με `is_officer` ή
`is_director`. Αξία = `shares · price_per_share`.
`available_at = filing_date + 1 trading day`. Join μόνο μέσω `asof_join`.
- `insider_cluster_buy(ticker, d)` = ≥ 2 **διαφορετικοί** insiders με
  `transaction_code == "P"` και συνολική αξία αγορών ≥ $50,000.
- `insider_heavy_sell(ticker, d)` = ≥ 2 **διαφορετικοί** insiders με
  `transaction_code == "S"` και συνολική αξία πωλήσεων ≥ $1,000,000, **και**
  καμία αγορά `P` στο ίδιο παράθυρο.
Ticker χωρίς κάλυψη → και τα δύο `False` (καμία πληροφορία = καμία παρέμβαση).
Το `test_no_lookahead` επεκτείνεται: future poisoning και στα insider δεδομένα
(αλλοίωση των filings μετά το T → καμία αλλαγή στα flags ≤ T).

3a **Event study (μόνο αναφορά).** Event = πρώτη μέρα που το
   `insider_cluster_buy` γίνεται True ανά ticker (νέο event μόνο μετά από 180
   μέρες χωρίς flag). Μόνο point-in-time members και καλυμμένα tickers.
   Forward returns 20/60/120 trading days από το Open της επόμενης μέρας,
   abnormal vs SPY (το παγωμένο `spy_20261222.parquet`) και vs equal-weight
   universe. t cluster-robust ανά μήνα event. Το ίδιο, χωριστά, για το
   `insider_heavy_sell`. Πίνακας ανά έτος.

3b **Διάγνωση στα trades του golden (μόνο αναφορά).** Για κάθε trade του
   golden baseline, τα δύο flags στην ημερομηνία απόφασης. Πίνακας:
   flagged vs μη-flagged → n, mean/median pnl, **ποσοστό εξόδων σε stop
   (guard/breakeven/floor)**, cluster-robust t της διαφοράς.
   Το κεντρικό ερώτημα, γραμμένο από πριν: *ξεχωρίζουν τα insider δεδομένα
   τα trades που καταλήγουν σε stop από αυτά που φτάνουν στον στόχο;*

3c **Backtest A/B (ΚΛΕΙΔΩΜΕΝΟ pre-registration).**
   *Υλοποίηση (Tier 1, opt-in):* νέα παράμετρος στο `run_backtest()`
   `candidate_hook: Callable | None = None`. Καλείται σε κάθε review date με
   (review_date, DataFrame υποψηφίων μετά τα hard filters και το threshold)
   και επιστρέφει DataFrame υποψηφίων (μπορεί να αφαιρεί γραμμές ή να αλλάζει
   σειρά, όχι να προσθέτει). `None` → byte-identical με το golden
   (`test_defaults_unchanged`). Ο hook βλέπει μόνο δεδομένα με
   `available_at < review_date` (μέσω `asof_join`).
   *Arms (ακριβώς δύο, πάνω στο κλειδωμένο baseline config, στο ίδιο snapshot):*
   - **I1 veto:** αφαιρούνται οι υποψήφιοι με `insider_heavy_sell == True`.
   - **I2 priority:** οι υποψήφιοι με `insider_cluster_buy == True` μπαίνουν
     πρώτοι στη σειρά (μεταξύ τους και για τους υπόλοιπους, η σειρά μένει
     όπως ήταν). Δεν αφαιρείται κανείς.
   `assert_single_change(kw, allowed={"candidate_hook"})`. Baseline = golden.
   *Ένα arm ΠΕΡΝΑΕΙ μόνο αν ισχύουν όλα:*
   1. Sharpe (μηνιαίο) **≥ golden + 0.10**
   2. MaxDD όχι χειρότερο από το golden κατά περισσότερο από **3pp**
   3. **≥ 300** trades
   4. Sharpe καλύτερο από το golden σε **≥ 6 από τα 11** test έτη της Φ1
      (2015 … 2025-07, ίδιος ορισμός έτους με τη Φ1), για σταθερότητα
   Μη αποφασιστικά: πόσα trades άλλαξαν (overlap με το golden), exit breakdown,
   πόσες φορές ενεργοποιήθηκε ο hook ανά έτος.
   *Αν περάσει:* πρόταση στο `docs/reports/phase-3-proposed.md` και καταγραφή
   του flag στο forward log (Φ2b) ως επιπλέον παραλλαγή. **Όχι** αλλαγή του
   `config_locked.py` από το Claude Code. *Αν δεν περάσει:* τα insider μένουν
   shadow/context στο email· καμία νέα παραλλαγή ορισμού στο 2011–2025.

---

## ΦΑΣΗ 4 — Options archive

4a **Features (οποτεδήποτε).** `experiments/options_features.py`: από το
   τοπικό archive (`OPTIONS_ARCHIVE_FOLDER`), ανά ticker ανά μέρα:
   ATM IV, put skew (IV put ~5% OTM − ATM IV), PCR OI, PCR volume,
   IV − realized vol 20d. `available_at` = timestamp του snapshot· αν το
   snapshot λήφθηκε μετά το κλείσιμο, χρησιμοποιείται από το Open της
   επόμενης μέρας. Έξοδος `experiments/output/options_features.parquet`.
   Αναφορά κάλυψης: μέρες, κενά, tickers ανά μέρα. **Καμία ανάλυση αποδόσεων.**

4b **Πρώτη ανάλυση — ΟΧΙ πριν 2027-02-01 και μόνο με ≥ 100 trading days.**
   Ημερήσιο cross-sectional Spearman IC κάθε feature με forward returns
   5 και 20 trading days (από το επόμενο Open), για (i) όλους τους PIT members,
   (ii) μόνο υποψήφιους MR (score ≥ 6.0). Μέσο IC, Newey-West t
   (lags = horizon). **Μόνο αναφορά.** Γράψε ρητά: ένα μόνο regime, κανένα
   stress event (εκτός αν συνέβη), το δείγμα πέφτει στην OOS περίοδο.
   Καμία ένταξη στο composite score σε αυτό το σχέδιο (το νωρίτερο τέλη 2027,
   μετά από τουλάχιστον ένα stress event, με νέο pre-registration).

---

## ΦΑΣΗ 5 — News archive

5a **Tags (οποτεδήποτε).** Ντετερμινιστικοί κανόνες keywords (όχι LLM),
   έκδοση `tags_v1`: `earnings`, `guidance`, `analyst_action`,
   `legal_regulatory`, `m_and_a`, `management_change`, `product_ops`,
   `macro_sector`, `other`. Εφάρμοσέ τους στο archive. Στο `claude_log.jsonl`
   (και αναδρομικά για τα picks από Αύγουστο) γράψε τα tag counts των
   7 ημερών πριν από κάθε pick. Unit tests για τους κανόνες.

5b **Αξιολόγηση — ΟΧΙ πριν 2027-06-01 και μόνο με ≥ 100 picks με
   forward return 20 ημερών.** Picks με `legal_regulatory` ή `guidance`
   tag vs picks χωρίς tag: διαφορά forward return, cluster-robust t.
   **Μόνο αναφορά.**

---

## ΦΑΣΗ 6 — Production hygiene (χαμηλό ρίσκο)

6.1 Config hash σε κάθε γραμμή log (roadmap 7.7).
6.2 `experiments/data_quality.py` (roadmap 0.7): tickers με κενά > 5 trading days,
    μηδενικό volume, μεταβολές > 40% χωρίς split. Μόνο αναφορά.
6.3 `logging` αντί για `print` **μόνο σε νέο κώδικα** (όχι refactor παλιού).
6.4 Error handling / retries στα νέα fetches της Φ2 (roadmap 7.5).

---

## Κάθε φάση τελειώνει με

- `pytest -q` πράσινο (και τα slow tests όταν άλλαξε το `backtester.py`)
- entry στο `docs/lab_notebook.md` (ΕΡΩΤΗΜΑ / ΠΑΡΑΜΕΤΡΟΙ / ΝΟΥΜΕΡΑ /
  ΜΗΧΑΝΙΣΜΟΣ / ΑΠΟΦΑΣΗ / ΕΠΟΜΕΝΟ), με το pre-registration σε προηγούμενο commit
- ενημερωμένο `docs/ROADMAP_STATUS.md`
- `docs/reports/phase-N.md`, push του branch, **στάση**
