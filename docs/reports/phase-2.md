# Φάση 2 — Shadow layer: scan log + email v2

## Σε μία πρόταση
Το close run γράφει πλέον κάθε μέρα τα top 60 του S&P 500 με στήλες insider / options / news που μόνο καταγράφονται, και το email δείχνει ξεχωριστή ενότητα «Shadow», αλλά δεν έχει τρέξει ακόμα στο GitHub.

## Τι πρέπει να κάνει ο Γιώργος (≤ 3 κουκκίδες)
- Πρόσθεσε το secret `FINNHUB_API_KEY` (Settings → Secrets and variables → Actions) και κάνε merge.
- Μετά το πρώτο close run, άνοιξε το `logs/scans/<ημερομηνία>_close.csv.gz`: δες αν το `shadow_opt_atm_iv` έχει τιμές και πόσο κράτησε το job.

## ΕΡΩΤΗΜΑ
Μπορούμε να μαζεύουμε καθημερινά context δίπλα στο score, χωρίς να αλλάξει το score και χωρίς να κινδυνεύει το email;

## ΠΑΡΑΜΕΤΡΟΙ
- Branch `phase-2-shadow-scan-log`. Κανένα backtest, άρα κανένα pre-registration run.
- Scorer αμετάβλητος. Κάθε γραμμή του log έχει `config_hash` = sha256(`LOCKED_SCORER` + έκδοση `trading-shared-data`).
- Αποφάσεις σου στη διάρκεια της φάσης: universe όλος ο S&P 500, αλλαγή workflow (commit των `logs/`, `FINNHUB_API_KEY`, timeout 40'), ειδήσεις μόνο από Finnhub.

### 2.0 — `trading-shared-data` 0.1.21 vs 0.1.31
`signals`, `data_engine`, `options_scanner`, `news_scanner`, `insider_transactions` είναι ίδια, άρα **τα scores δεν αλλάζουν**. Διαφέρουν:
- `regime_detector`: 4ο σήμα (dispersion) και επιβεβαίωση 3 ημερών. Αλλάζει μόνο τη γραμμή Regime του email· το baseline τρέχει χωρίς regime. Αποφάσισες να συνεχίσω.
- `ticker_provider`: τα `BRK-B` / `BF-B` διορθώνονται στη 0.1.31 (στην 0.1.21 κόβονταν).
- `fundamentals`: διαφέρει, δεν χρησιμοποιείται από scorer ή backtest.

Δεν έγινε καμία αναβάθμιση.

## ΝΟΥΜΕΡΑ (dry run, όχι πραγματικό close)

| | πριν | τώρα |
|---|---|---|
| Γραμμές ανά ημέρα στο αρχείο | 0 (μόνο picks ≥ 6.5 στο `claude_log`) | 60 × 51 στήλες |
| Insider με τιμή | — | 52% με άδειο cache |
| ATM IV με τιμή | — | 3% (πριν ανοίξει η αγορά) |
| News με τιμή | — | 0% (δεν υπάρχει key τοπικά) |
| Διάρκεια script, ζεστά caches | — | ~10 λεπτά (χωρίς θεμελιώδη και Claude) |

Πρώτο dry run με κρύα caches: 17.6 λεπτά. Γι' αυτό το email φεύγει πλέον **πριν** από το scan του S&P, τα shadow fetches έχουν όριο χρόνου και το job πήγε από 25 σε 40 λεπτά. Δεν χρειάστηκε η εφεδρεία των top 30.

Δείγμα από το email:

```
Shadow — μόνο παρατήρηση
(δεν μπαίνει στο score, δεν φιλτράρει, δεν αλλάζει σειρά)
GOOG
  Options: ATM IV 46% (λήξη 2026-12-31) · implied move ±7.7% · PCR OI 0.56 · skew put5−call5 -29.6 μον.
  Insider 90ημ: αγορές P N/A (N/A insiders, $N/A) · πωλήσεις $N/A (θορυβώδες) · cluster buy: N/A
  News 7ημ: N/A
```

Το skew −29.6 είναι από ώρα πριν το άνοιγμα. Μην του δώσεις βάρος.

## ΜΗΧΑΝΙΣΜΟΣ
**Options.** Όταν ένα συμβόλαιο δεν έχει bid και ask, το yfinance δεν αφήνει το IV κενό, βάζει placeholder. Στο πρώτο dry run το DHI έδειχνε ATM IV 3.1% και πολλές μετοχές 1.56% (= 1/64), που θα έγραφαν implied move 0.3%. Τώρα το IV βγαίνει μόνο από συμβόλαια με bid > 0 και ask > 0, σε strike έως 2.5% από τον στόχο· αλλιώς N/A.

**Insider.** Για ημερομηνία scan d μετράνε filings με `filing_date` στις 90 ημέρες **πριν** το d. `cluster_buy`: π.χ. δύο officers με αγορές P των $30.000 ο καθένας → $60.000 ≥ $50.000 → ΝΑΙ. Ένας με $90.000 → όχι. Αν δεν προλάβει να κατέβουν όλα τα filings ενός ticker, γράφεται N/A και όχι μερικό πλήθος.

Η βάση **δεν έχει πίνακα insider**, οπότε η πηγή είναι live SEC. Τα filings κρατιούνται σε cache (`logs/scans/insider_form4/`, ονόματα μόνο ως hash), άρα η κάλυψη ανεβαίνει τις πρώτες ημέρες.

## ΑΠΟΦΑΣΗ
Δεν υπάρχει pre-registered κριτήριο απόδοσης για τη Φ2. Ο κανόνας shadow τηρείται: οι τιμές δεν μπαίνουν σε score, φίλτρο ή σειρά. Το Claude τις βλέπει ως context με το prompt v2 (το v1 έμεινε αμετάβλητο) και οι raw τιμές γράφονται στο `claude_log.jsonl`.

## ΕΠΟΜΕΝΟ
Έλεγχος του πρώτου πραγματικού close run. Μετά Φάση 1.

## Τι ΔΕΝ έκανα / τι βρήκα και άφησα
- **Το workflow δεν έχει τρέξει.** Ούτε το Claude με το prompt v2 (τα dry runs είχαν `ALERT_NO_CLAUDE=1`).
- **Άγνωστο αν υπάρχουν quotes στις 16:05 ET.** Αν το `shadow_opt_atm_iv` βγαίνει σχεδόν πάντα κενό, θέλει άλλη ώρα ή άλλη πηγή.
- **Το δικό σου options archive** (`data_local/options/`) έχει το ίδιο θέμα: στα 6 τελευταία αρχεία, όσα έχουν ώρα πριν το άνοιγμα των ΗΠΑ έχουν συνήθως bid/ask μόνο στο 5–9% των συμβολαίων (με εξαίρεση ένα στο 70%). Αφορά τη Φ4a.
- Το archive δεν διαβάζεται από το GitHub Actions, γι' αυτό η Φ2 χρησιμοποιεί live yfinance, όπως λέει το σχέδιο.
- **Skew:** το WORK_PLAN 2.1 λέει put5 − call5, το 4a λέει put5 − ATM. Κατέγραψα το πρώτο, μαζί με `atm_iv`, `iv_put5`, `iv_call5`, ώστε να βγαίνει και το δεύτερο.
- Τα tags ειδήσεων (`tags_v1`, `experiments/shadow/news_tags.py`) γράφτηκαν εδώ· η Φ5a τα εφαρμόζει όπως είναι.
- Το `shadow_monitor` δεν έχει βγάλει ακόμα αρχείο, γιατί δεν υπάρχουν scans.

## Tests: 43 passed · protected files unchanged: ✅
