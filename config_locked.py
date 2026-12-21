"""
config_locked.py — Η ΜΟΝΑΔΙΚΗ πηγή του κλειδωμένου baseline config.
═══════════════════════════════════════════════════════════════════════════════

ΓΙΑΤΙ ΥΠΑΡΧΕΙ
  Τον Σεπτέμβριο 2026 το config cell του notebook είχε «κολλήσει» σε
  SIGNAL_THRESHOLD=6.5 / TARGET_ATR_MULT=4.0 και μόλυνε τα αποτελέσματα των
  Φάσεων 2 και 4. ΠΡΟΣΟΧΗ: τα defaults του run_backtest() στο backtester.py
  είναι ΑΚΟΜΑ 6.5 / 4.0. Άρα:

      ► ΚΑΝΕΝΑ script δεν καλεί ποτέ run_backtest() με defaults.
      ► Κάθε κλήση ξεκινά από baseline_kwargs() και αλλάζει ΡΗΤΑ μόνο τη
        μία μεταβλητή που ελέγχεται, μέσω assert_single_change().

ΠΟΙΟΣ ΤΟ ΑΛΛΑΖΕΙ
  Μόνο ο Γιώργος, χειροκίνητα. Το Claude Code έχει deny στο αρχείο
  (.claude/settings.json). Αλλαγή του baseline = νέο PR με αιτιολόγηση και
  rerun του golden test.

ΤΙ ΑΝΤΙΣΤΟΙΧΕΙ
  Το επίσημο baseline της Φάσης 6 (Οκτ 2026, realistic_stop_fills=True):
      annual +9.14% · Sharpe 0.49 · MaxDD -22.75% · 693 trades
  (no_regime, fixed_fractional, χωρίς sector cap / correlation filter,
   point-in-time membership, 2011-01-01 → μία μέρα πριν το OOS_START)
"""

from __future__ import annotations

import copy

from out_of_sample import OOS_START  # "2025-08-01" — ΔΕΝ αγγίζεται

# ── Αναμενόμενα νούμερα baseline (για το golden test, Φάση 0) ──────────────
EXPECTED_BASELINE = {
    "annual_return_pct": 9.14,
    "sharpe": 0.49,
    "max_drawdown_pct": -22.75,
    "n_trades": 693,
}
# Ανοχές λόγω data refresh του yfinance (όχι λόγω κώδικα):
BASELINE_TOLERANCE = {
    "annual_return_pct": 1.0,   # ±1.0 pp
    "sharpe": 0.05,             # ±0.05
    "max_drawdown_pct": 1.5,    # ±1.5 pp
    "n_trades_rel": 0.03,       # ±3%
}

# Τελευταία επιτρεπτή ημερομηνία για ΟΠΟΙΟΔΗΠΟΤΕ research run.
RESEARCH_END = "2025-07-31"
assert RESEARCH_END < OOS_START, "RESEARCH_END must be strictly before OOS_START"

# ── Scorer (ίδιο με scorer_weights_cfg του notebook, cell #12) ────────────
# PCR (15%) υπάρχει μόνο στον live scanner· στο backtest δεν υπάρχει ιστορικό
# PCR και τα 5 βάρη κανονικοποιούνται μέσα στο backtester.py.
LOCKED_SCORER = dict(
    w_rsi=0.30, w_bb=0.20, w_mr=0.15, w_stochrsi=0.10, w_williams=0.10,
    rsi_period=14, bb_period=20, bb_std=2.0, mr_period=252,
    atr_period=14, volume_period=20,
    stoch_rsi_period=14, stoch_smooth_k=3, stoch_smooth_d=3,
    williams_period=14, rsi_max=50.0, min_avg_volume=500_000,
)

# ── Backtest (ΟΛΑ ρητά — τίποτα δεν αφήνεται στα defaults) ────────────────
_LOCKED_BACKTEST = dict(
    start_date="2011-01-01",
    end_date=RESEARCH_END,
    initial_capital=10_000,
    regime_detector=None,              # no_regime = επίσημο baseline
    top_n=5,
    signal_threshold=6.0,              # 🔒 ΟΧΙ 6.5 (default του run_backtest)
    max_hold_days=365,
    review_frequency="monthly",
    use_dispersion_sizing=False,
    target_atr_mult=6.0,               # 🔒 ΟΧΙ 4.0 (default του run_backtest)
    atr_trail_mult=2.5,
    guard_days=15,
    hard_floor_atr=3.0,
    trail_trigger_atr=1.0,
    exit_score_threshold=5.0,
    bear_regime_exit=True,             # χωρίς regime_detector δεν έχει επίδραση
    benchmark_ticker="SPY",
    sizing_method="fixed_fractional",
    sectors=None,                      # sector cap OFF
    max_pairwise_correlation=None,     # correlation filter OFF
    slippage_pct=0.0005,
    next_open_entry=True,
    apply_transaction_costs=True,
    show_cost_comparison=False,        # μόνο για λιγότερο output
    commission_per_share=0.005,
    commission_min=1.00,
    commission_max_pct=0.01,
    tiebreak_seed=None,                # ντετερμινιστικό αλφαβητικό tie-break
    realistic_stop_fills=True,         # 🔒 επίσημο από Οκτ 2026
)


def baseline_kwargs(data, membership) -> dict:
    """Πλήρη kwargs για run_backtest(). Πάντα νέο αντίγραφο."""
    kw = copy.deepcopy(_LOCKED_BACKTEST)
    kw["scorer_weights"] = copy.deepcopy(LOCKED_SCORER)
    kw["data"] = data
    kw["membership"] = membership
    return kw


def assert_single_change(kwargs: dict, allowed: set[str]) -> None:
    """
    Σταματά το run αν το kwargs διαφέρει από το baseline σε οτιδήποτε
    πέρα από τα `allowed` κλειδιά. Κάθε experiment script το καλεί
    ΠΡΙΝ το run_backtest().
    """
    ref = dict(_LOCKED_BACKTEST, scorer_weights=LOCKED_SCORER)
    diffs = []
    for k, v in ref.items():
        if k in allowed:
            continue
        if kwargs.get(k, "<missing>") != v:
            diffs.append((k, v, kwargs.get(k, "<missing>")))
    extra = set(kwargs) - set(ref) - {"data", "membership"} - allowed
    if diffs or extra:
        raise AssertionError(
            f"CONFIG DRIFT — άλλαξαν πεδία εκτός του επιτρεπτού {allowed}: "
            f"{diffs} | άγνωστα κλειδιά: {sorted(extra)}"
        )
    if kwargs.get("end_date") is None or str(kwargs["end_date"]) >= OOS_START:
        raise AssertionError("OOS GUARD — end_date πρέπει να είναι < OOS_START")
