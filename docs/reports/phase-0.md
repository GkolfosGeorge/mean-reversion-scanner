# Φάση 0 — Δίχτυ ασφαλείας

## Σε μία πρόταση
Το baseline αναπαράγεται μέσα στις ανοχές (8.99% / Sharpe 0.50 / MaxDD −22.75% / 688 trades), το config του notebook ταυτίζεται με το `config_locked.py`, και υπάρχουν πλέον tests που πιάνουν αλλαγή συμπεριφοράς, look-ahead, διαρροή στο OOS και config drift.

## Τι πρέπει να κάνει ο Γιώργος (≤ 3 κουκκίδες)
- Έλεγξε τον πίνακα config και τα golden νούμερα, κάνε merge το `phase-0-safety-net`.
- **Πριν τη Φάση 1** αποφάσισε για τα ευρήματα 1 και 2 στο τέλος (ATR που αλλάζει κάθε μήνα, daily equity curve). Το WORK_PLAN τα υποθέτει διαφορετικά από τον κώδικα.
- Πριν τη Φάση 3: το τοπικό insider archive ξεκινά από 2023-08. Χρειάζεται backfill ή επιβεβαίωση ότι η βάση έχει δεδομένα από 2011.

## ΕΡΩΤΗΜΑ
Αναπαράγεται το επίσημο baseline από τον σημερινό κώδικα πάνω σε παγωμένα δεδομένα;

## ΠΑΡΑΜΕΤΡΟΙ
- Branch `phase-0-safety-net`, pre-registration commit `8179e60` (πριν από το run).
- `baseline_kwargs()` χωρίς καμία αλλαγή, 2011-01-01 → 2025-07-31.
- Snapshot `experiments/output/frozen/data_20261221.parquet` (sha256 `333c4cf5…`), 16314 γραμμές, 652 tickers, 1962-01-02 → 2026-10-26. Membership `dd6a14f7…`, 1258 γραμμές.
- Περιβάλλον: Python 3.13.9 (anaconda), pandas 3.0.5, numpy 2.5.2, pytest 8.4.2.

### Πίνακας config (0.2)

| Παράμετρος | notebook | config_locked | ίδιο; |
|---|---|---|---|
| w_rsi / w_bb / w_mr / w_stochrsi / w_williams | .30 / .20 / .15 / .10 / .10 | ίδια | ✅ |
| rsi / bb / bb_std / mr / atr / volume | 14 / 20 / 2.0 / 252 / 14 / 20 | ίδια | ✅ |
| stoch_rsi / k / d / williams | 14 / 3 / 3 / 14 | ίδια | ✅ |
| rsi_max / min_avg_volume | 50.0 / 500000 | ίδια | ✅ |
| signal_threshold / target_atr_mult | 6 / 6.0 | 6.0 / 6.0 | ✅ |
| guard_days / hard_floor_atr | 15 / 3.0 | 15 / 3.0 | ✅ |
| trail_trigger_atr / atr_trail_mult | 1.0 / 2.5 | 1.0 / 2.5 | ✅ |
| exit_score_threshold / max_hold_days | 5.0 / 365 | 5.0 / 365 | ✅ |
| top_n / capital / start | 5 / 10000 / 2011-01-01 | ίδια | ✅ |
| end_date | 2026-06-01 | 2025-07-31 | αναμενόμενη διαφορά |

Το W_PCR (.15) του notebook δεν περνά στο backtest, όπως και στο `config_locked`. Το dict των βαρών βρίσκεται στο cell με ετικέτα `#10` (το WORK_PLAN γράφει `#12`).

Προσοχή: το κύριο cell backtest του notebook **δεν** περνά `realistic_stop_fills`, άρα παίρνει το default `False`. Αν το τρέξεις από εκεί, δεν βγάζει τα επίσημα νούμερα.

## ΝΟΥΜΕΡΑ

| Μετρική | Επίσημο | Golden | Διαφορά | Ανοχή |
|---|---|---|---|---|
| Annual return | +9.14% | +8.99% | −0.15 | ±1.0 ✅ |
| Sharpe | 0.49 | 0.50 | +0.01 | ±0.05 ✅ |
| Max drawdown | −22.75% | −22.75% | 0.00 | ±1.5 ✅ |
| Trades | 693 | 688 | −5 | ±20.8 ✅ |

Άλλα: total +250.65%, τελικό κεφάλαιο 35065 από 10000, win rate 37.5%, κόστη 1658.

| exit_reason | n | mean pnl% | median pnl% | μερίδιο Σpnl% | Διάγνωση WORK_PLAN |
|---|---|---|---|---|---|
| stop_trail | 301 | +1.59 | −0.04 | 49% | 305, +1.62, −0.04 |
| stop_breakeven | 180 | −3.37 | −2.46 | −62% | 180, −3.37 |
| stop_guard | 90 | −8.94 | −7.97 | −82% | — |
| target_2 | 72 | +21.56 | +17.32 | 158% | 72 |
| score_deterioration | 40 | +9.19 | +6.33 | 37% | 40 |
| end_of_backtest | 5 | −0.87 | +1.00 | 0% | — |

`target_2` + `score_deterioration` = 112 trades (16%) → 195% του αθροίσματος pnl% (διάγνωση: ~193%). Το `metrics.json` γράφει και το μερίδιο σε **χρήμα** (261%), που διαφέρει επειδή το κεφάλαιο μεγαλώνει με τον χρόνο.

Η διαφορά των 5 trades δεν διερευνήθηκε. Πιθανή αιτία είναι αλλαγή δεδομένων του yfinance (cache της 27/10/2026), αλλά δεν το απέδειξα.

## ΜΗΧΑΝΙΣΜΟΣ

**Πώς δουλεύει το future poisoning.** Για T = 2020-03-31: παίρνουμε 80 μέλη του δείκτη, και σε ένα αντίγραφο πολλαπλασιάζουμε κάθε μπάρα μετά το T με τυχαίο αριθμό 0.5–1.5 (μια τιμή 100 γίνεται π.χ. 63 ή 141) και ανακατεύουμε το volume. Τρέχουμε το baseline και στα δύο. Ό,τι αποφασίστηκε έως το T πρέπει να είναι ψηφίο προς ψηφίο ίδιο. Πέρασε και στα 3 cutoffs. Υπάρχει και αρνητικός έλεγχος: αν το δηλητήριο ξεκινήσει 3 μήνες **πριν** το T, ο έλεγχος αποτυγχάνει, άρα δεν είναι κενός.

**Ένα πραγματικό trade: JPM.** Είσοδος 2022-03-01 στα 125.12. Για 15 ημερολογιακές μέρες ισχύει μόνο το hard floor (entry − 3·ATR). Στις 2022-03-16 τελειώνει το guard, η μετοχή δεν έχει ανέβει +1·ATR, άρα ενεργοποιείται stop στην τιμή εισόδου. Η μετοχή όμως ανοίγει στα 120.44, ήδη **κάτω** από το stop. Με realistic fills πωλείται στο Open (μείον slippage): 120.38, δηλαδή −3.79%.

Αυτό δεν είναι εξαίρεση: **171 από τα 180** `stop_breakeven` γίνονται την πρώτη μέρα μετά το guard, και στα 160 από αυτά η μετοχή ανοίγει κάτω από την είσοδο. Στην πράξη το «breakeven stop» λειτουργεί ως έξοδος των χαμένων θέσεων στις 15 μέρες. Είναι περιγραφική παρατήρηση στο ήδη υπάρχον baseline, όχι απόδειξη ότι άλλος κανόνας θα ήταν καλύτερος. Αυτό θα το κρίνει η Φ1.

## ΑΠΟΦΑΣΗ
Και οι 4 μετρικές εντός ανοχών → το golden γίνεται δεκτό. Καμία διαφορά config → συνεχίζουμε. Το `tests/golden/**` γίνεται Tier 0 μετά το merge.

## ΕΠΟΜΕΝΟ
Φάση 2 (scan log + email v2), σύμφωνα με τη σειρά του WORK_PLAN.

## Τι ΔΕΝ έκανα / τι βρήκα και άφησα

Δεν άλλαξα το `backtester.py`, δεν έτρεξα πείραμα, δεν άγγιξα notebook, workflows ή `data_local/`.

### Ευρήματα που θέλουν απόφαση
1. **Το ATR δεν μένει στην τιμή εισόδου.** Στο μηνιαίο re-score, αν το score μένει ≥ 5.0, γίνεται `pos["atr_at_entry"] = νέο ATR` (`backtester.py`, γρ. 897–899). Άρα hard floor και trailing μετακινούνται κάθε μήνα. Το WORK_PLAN 1.1 γράφει «ATR = ATR στην είσοδο (όπως σήμερα)». Παράδειγμα: είσοδος 100, ATR 2 → floor 94· αν τον επόμενο μήνα ATR 4, το floor πάει στο 88.
2. **Δεν υπάρχει daily equity curve.** Ο backtester γράφει equity μόνο στις μηνιαίες review dates (`periods_per_year=12`). Το WORK_PLAN 1.2 ζητά daily Sharpe. Χρειάζεται είτε ανακατασκευή στο `experiments/` από τα trades είτε opt-in προσθήκη.

### Άλλα ύποπτα σημεία (δεν τα διόρθωσα)
- Η έξοδος `score_deterioration` αποφασίζει με το close της review day και γεμίζει στο **ίδιο** close. Η κόκκινη γραμμή 1 λέει score από την προηγούμενη, fill στο Open (οι είσοδοι το τηρούν). Το future poisoning δεν το πιάνει, γιατί δεν χρησιμοποιεί δεδομένα μετά την ημέρα.
- Stop/target δεν ελέγχονται την ημέρα εισόδου.
- Οι έξοδοι εφαρμόζονται μόνο έως την τελευταία review date. Τα stops του Ιουλίου 2025 (μετά την 1/7) δεν ελέγχονται· οι θέσεις κλείνουν ως `end_of_backtest`.
- Το force-close `delisted` κοιτάζει την τελευταία μέρα δεδομένων κάθε ticker. Οριακά αυτό είναι γνώση του μέλλοντος. Το poisoning δεν το ελέγχει (δεν αφαιρεί γραμμές).
- **Survivorship:** ζητούνται 844 tickers, τα δεδομένα έχουν 652. Περίπου 190 (κυρίως delisted) λείπουν.
- **Περιβάλλον:** το `requirements.txt` ζητά `trading-shared-data` v0.1.31. Το anaconda Python έχει **0.1.21**· το 0.1.31 είναι στο Python 3.14, όπου τρέχει και το kernel του notebook. Τα `data_engine` και `membership_local` είναι ίδια στις δύο εκδόσεις, το `regime_detector` διαφέρει (δεν χρησιμοποιείται στο baseline). Δεν έκανα `pip install`.
- `load_data()`: μία σκόπιμη διαφορά από το notebook. Δεν κάνει refresh του cache όταν είναι παλιότερο από 24 ώρες, ώστε να μη γράφει πάνω του.
- Το `test_defaults_unchanged` και το poisoning χρειάζονται το snapshot, που είναι τοπικό (gitignored). Σε άλλο μηχάνημα αποτυγχάνουν με «snapshot missing». **Μη σβήσεις το `experiments/output/frozen/`.**
- Πρόσθεσα `pytest.ini` (`testpaths = tests`), αλλιώς το pytest θα μάζευε και το `cost_stress_test.py`.
- Το `experiments/output/` ήταν ήδη στο `.gitignore`.

### Archives στο `data_local/` (μόνο ανάγνωση)

| Φάκελος | Αρχεία | Εύρος | Μέγεθος ανά αρχείο | Βασικές στήλες | Κενά / σημειώσεις |
|---|---|---|---|---|---|
| `options/` | 88 parquet | 2026-07-21 → 2026-12-16 | ~119k γραμμές, ~500 tickers | ticker, expiration, option_type, strike, bid, ask, volume, open_interest, implied_volatility, underlying_price, snapshot_date | λείπουν 30 από 107 καθημερινές (συνεχόμενα 2026-10-13 → 10-26)· 11 αρχεία Σαββατοκύριακου· 13 ή 15 στήλες· υπάρχουν IV ≈ 0.00001 |
| `news/` | 78 parquet | 2026-08-11 → 2026-12-16 | ~7.5k γραμμές, ~480 tickers | ticker, headline, summary, source, published_at, snapshot_date | λείπουν 27 από 92 καθημερινές· 13 αρχεία Σαββατοκύριακου |
| `insider_transactions/` | 1 parquet | filing_date 2023-08-14 → 2026-11-23 | 305802 γραμμές, 735 tickers | ticker, cik, filing_date, is_officer, is_director, transaction_code, shares, price_per_share | 11879 αγορές `P`· το `transaction_date` έχει λάθος τιμές (έτος 0024, 2028)· ημερομηνίες ως string |
| `earnings_surprise/` | 1 parquet | 2008-04-16 → 2026-12-10 | 12768 γραμμές, 515 tickers | ticker, report_date, eps_estimate, eps_actual, surprise_pct | εκτός WORK_PLAN |
| `short_interest/` | 127 parquet | 2021-08-13 → 2026-11-30 | ~20k symbols | symbolCode, settlementDate, currentShortPositionQuantity, daysToCoverQuantity | κενά 13–33 ημέρες· το `settlementDate` δεν είναι ημερομηνία δημοσίευσης· εκτός WORK_PLAN |

## Tests: 22 passed · protected files unchanged: ✅
