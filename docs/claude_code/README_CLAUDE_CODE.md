# Πώς τρέχεις το project με Claude Code

## Εγκατάσταση (μία φορά, ~15 λεπτά)

1. Αντέγραψε τα αρχεία στη ρίζα του repo
   (`C:\Users\georg\Google Drive\Python Finance\mean_reversion_script`):
   - `CLAUDE.md` → ρίζα
   - `config_locked.py` → ρίζα
   - `claude_settings.json` → **μετονόμασε** σε `.claude\settings.json`
     (φτιάξε τον φάκελο `.claude` αν δεν υπάρχει)
   - `docs\claude_code\WORK_PLAN.md` και `docs\claude_code\README_CLAUDE_CODE.md`
2. **Έλεγξε με το μάτι το `config_locked.py`** (5 λεπτά, είναι το πιο σημαντικό βήμα).
   Τα 6.0 / 6.0 / 30-20-15-10-10 / realistic_stop_fills=True πρέπει να είναι αυτά που ξέρεις.
3. Στο `.gitignore` πρόσθεσε **δύο** γραμμές, **πριν** αντιγράψεις τα archives:
   ```
   experiments/output/
   data_local/
   ```
   Μετά φτιάξε τον φάκελο `data_local\` στη ρίζα του repo και αντίγραψε μέσα:
   `data_local\options\`, `data_local\news\`, `data_local\insider_transactions\`.
   Έλεγξε με `git status` ότι **δεν** εμφανίζεται τίποτα από το `data_local`.
   (Το repo είναι δημόσιο: αν μπουν στο git, ανεβαίνουν σε όλο τον κόσμο,
   και αρχεία > 100 MB θα κάνουν το push να αποτύχει.)
4. Αν θέλεις να αλλάξεις κάποιο pre-registered κριτήριο (π.χ. το πλέγμα των 48
   συνδυασμών της Φάσης 1, το «Sharpe ≥ SPY», τα $50,000 για insider), **κάν' το τώρα** στο `WORK_PLAN.md`,
   πριν τρέξει οτιδήποτε. Μετά δεν αλλάζει.
5. Commit στο main μόνος σου:
   `git add -A && git commit -m "chore: Claude Code governance (CLAUDE.md, locked config, work plan)" && git push`
6. *(Προαιρετικό)* Προστασία του main στο GitHub (Settings → Branches → «Require a
   pull request before merging»). **Προσοχή:** θα μπλοκάρει και τα commits του bot
   του `mega_cap_alert` στο `logs/`. Άρα μην το ενεργοποιήσεις χωρίς να αλλάξουμε
   πρώτα το workflow. Το push στο main είναι ήδη απαγορευμένο στο `settings.json`.
7. Άνοιξε τερματικό στον φάκελο του repo και τρέξε `claude`.

## Κάθε φάση = μία session

Ανοίγεις `claude` στον φάκελο, επικολλάς το αντίστοιχο prompt, φεύγεις.
Όταν τελειώσει: διαβάζεις το `docs/reports/phase-N.md` στο branch, κάνεις
Pull Request → Merge στο GitHub. Αν κάτι δεν σου αρέσει, δεν κάνεις merge.

Αν σε ρωτήσει για άδεια (π.χ. αλλαγή στο `backtester.py`), δες τι αλλάζει.
Αν ρωτήσει κάτι που δεν καταλαβαίνεις, φέρε την ερώτηση εδώ στο chat.

### Φάση 0
```
Διάβασε το CLAUDE.md και το docs/claude_code/WORK_PLAN.md ολόκληρα.
Κάνε ΜΟΝΟ τη Φάση 0 (δίχτυ ασφαλείας), βήμα-βήμα όπως ορίζεται.
Δεν τρέχεις κανένα πείραμα, δεν αλλάζεις το backtester.py.
Στο τέλος γράψε την αναφορά docs/reports/phase-0.md, κάνε push το branch και σταμάτα.
```

### Φάση 1
```
Διάβασε το CLAUDE.md και το docs/claude_code/WORK_PLAN.md.
Κάνε ΜΟΝΟ τη Φάση 1 (walk-forward είσοδος/έξοδος).
Βήμα 1: υλοποίησε τις παραλλαγές A/B ως opt-in στο backtester.py με τα unit tests,
το experiments/dsr.py με το test του, και επιβεβαίωσε ότι το test_defaults_unchanged περνάει.
Κάνε commit και push και ΣΤΑΜΑΤΑ για να εγκρίνω τον κώδικα.
(Σε επόμενη session, μετά την έγκρισή μου:)
Βήμα 2: γράψε και κάνε commit το pre-registration entry στο lab notebook,
τρέξε τους 48 συνδυασμούς ΜΙΑ φορά τον καθένα και μετά το walk-forward.
Εφάρμοσε το κριτήριο μηχανικά. Κανένας συνδυασμός εκτός πλέγματος.
Γράψε την αναφορά, κάνε push και σταμάτα.
```

### Φάση 1.5 (μόνο αν η Φ1 πέρασε και άλλαξες εσύ το config_locked.py)
```
Διάβασε το CLAUDE.md και το WORK_PLAN.md. Κάνε τη Φάση 1.5:
νέο golden στο ίδιο snapshot, ενημέρωση των stop/target στο mega_cap_alert.py
και στο update_portfolio_tracker.py αν χρειάζεται. Dry run, αναφορά, push, στάση.
```

### Φάση 2 (αμέσως μετά τη Φάση 0, πριν τη Φάση 1)
```
Διάβασε το CLAUDE.md και το WORK_PLAN.md. Κάνε ΜΟΝΟ τη Φάση 2
(shadow layer: scan log με insider/news/options στήλες, μηνιαία εικόνα shadow,
context στο email, prompt v2 αν πληρούται η προϋπόθεση).
Οι shadow στήλες ΔΕΝ επηρεάζουν score, φίλτρα ή σειρά. Το prompt v1 μένει αμετάβλητο.
Dry run τοπικά, δείγμα email και δείγμα scan log στην αναφορά, push, στάση.
```

### Φάση 2b (μετά το merge της Φάσης 2)
```
Διάβασε το CLAUDE.md και το WORK_PLAN.md. Κάνε ΜΟΝΟ τη Φάση 2b (forward log εξόδων:
fwd_baseline, fwd_B20, fwd_B40). Χρησιμοποίησε το _check_exit_daily του backtester.py με import,
όχι αντιγραφή. Unit tests, dry run, και αν χρειαστεί αλλαγή στο workflow YAML ρώτα με πρώτα.
Αναφορά, push, στάση.
```

### Φάση 3
```
Διάβασε το CLAUDE.md και το WORK_PLAN.md. Κάνε ΜΟΝΟ τη Φάση 3 (insider).
Ξεκίνα από το 3.0 (κάλυψη). Αν δεν πληρούνται οι προϋποθέσεις, σταμάτα και ρώτα.
Μετά 3a και 3b (μόνο αναφορά). Για το 3c: υλοποίησε πρώτα το candidate_hook ως opt-in,
επιβεβαίωσε το test_defaults_unchanged, κάνε commit το pre-registration στο lab notebook,
και ΜΕΤΑ τρέξε τα δύο arms (I1, I2) ΜΙΑ φορά το καθένα. Οι ορισμοί είναι κλειδωμένοι.
Εφάρμοσε το κριτήριο μηχανικά. Αναφορά, push, στάση.
```

### Φάση 4a / 5a / 6
```
Διάβασε το CLAUDE.md και το WORK_PLAN.md. Κάνε ΜΟΝΟ τη Φάση <4a | 5a | 6>.
Καμία ανάλυση αποδόσεων σε αυτή τη φάση. Αναφορά, push, στάση.
```

### Φάση 4b (από 1/2/2027) · Φάση 5b (από 1/6/2027)
```
Διάβασε το CLAUDE.md και το WORK_PLAN.md. Κάνε ΜΟΝΟ τη Φάση <4b | 5b>.
Έλεγξε πρώτα τις προϋποθέσεις ημερομηνίας και δείγματος· αν δεν πληρούνται, σταμάτα.
Μόνο αναφορά, καμία αλλαγή σε score ή config.
```

## Τι κάνεις αν κάτι πάει στραβά
- Δεν κάνεις merge. Το main μένει όπως ήταν.
- Αν η αναφορά λέει «σταμάτησα γιατί…», φέρε το εδώ στο chat.
- Για επαναφορά τοπικά: `git switch main` (το branch μένει για να το δούμε).
