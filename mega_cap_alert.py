# mega_cap_alert.py
"""
Automated Mega-Cap Alert + Watchlist Digest (single email)
─────────────────────────────────────────────────────────────────────────────
Standalone script — does NOT go through the notebook. Designed to run on a
GitHub Actions schedule (2x/day: market open + market close).

Sends ONE email per run with two sections:

  1. MEGA-CAP ALERTS — scans the market-cap tier(s) you configure
     (ALERT_CAP_TIERS, see scorer_mr.CAP_TIERS) and includes a ticker ONLY
     if its score >= ALERT_SCORE_THRESHOLD. Same compute_scores() logic as
     the manual weekly notebook scan.

  2. WATCHLIST — a fixed list of tickers you name yourself (WATCHLIST,
     can be anything yfinance recognizes — not limited to the S&P 500).
     These are ALWAYS included in the email, regardless of score, RSI, or
     volume — every hard filter is disabled for this section on purpose.
     Good for names you want to track daily no matter what (e.g. BABA,
     NBIS), not just when they happen to look like a technical opportunity.
     The only thing that can still exclude a ticker here is a genuine data
     problem (ticker not found, or not enough trading history yet).

The email is sent whenever there's anything to report — which, since the
watchlist is unconditional, is effectively every run (unless WATCHLIST is
empty AND no mega-cap ticker qualifies).

── CONFIG ─────────────────────────────────────────────────────────────────
Edit ALERT_SCORE_THRESHOLD, ALERT_CAP_TIERS, and WATCHLIST below.

Uses Yahoo SMTP (smtp.mail.yahoo.com). The env var names below still say
"GMAIL_*" for historical reasons — they hold Yahoo credentials now, the
names just weren't renamed to avoid touching the GitHub Secrets / workflow
config. Functionally it's Yahoo, not Gmail.

── FUNDAMENTALS (single-asset-analyzer, Oct 2026) ───────────────────────────
Under each mega-cap ticker: a 3–6 line valuation/quality card; under each
watchlist ticker: one line (nothing for ETFs / foreign filers). Comes from
single-asset-analyzer's valuation/quick.py. It is INFORMATION, not a filter,
and it can never block the email: no DATABASE_URL, a package that won't
import, a database or Yahoo error, or the time budget running out all just
mean "no card" for that ticker — the technical alert is sent as before.

── SECRETS (set as GitHub repo secrets, read via env vars) ──────────────────
  DATABASE_URL        - Neon Postgres connection string (fundamentals card)
  GMAIL_USER          - sender Yahoo address (despite the name)
  GMAIL_APP_PASSWORD  - Yahoo App Password (NOT your regular password —
                         generate one from Yahoo Account Security ->
                         "Generate app password")
  ALERT_RECIPIENT     - where to send the alert (can be the same as GMAIL_USER)
  CLAUDE_CODE_OAUTH_TOKEN - Claude Pro token from `claude setup-token` (Claude section)

── CLAUDE + REGIME (Nov 2026) ───────────────────────────────────────────────
Top of the mail: one market-regime line (regime_detector, breadth off).
End of the mail: Claude's commentary (claude_review.py, prompt in
prompts/claude_prompt_v1.md). On the run named in LOG_RUNS (env ALERT_RUN,
set by the workflow) every mega-cap verdict is appended to
logs/claude_log.jsonl and committed back to the repo. Like the cards, both
are INFORMATION: any failure -> the mail goes out without them.

── SHADOW LAYER (WORK_PLAN Phase 2, experiments/shadow/) ───────────────────
Insider / options / news values are RECORDED, never used: they do not enter
the score, filter anything or change the order. The close run writes
logs/scans/<bar date>_close.csv.gz (top 60 of the WHOLE S&P 500); every run
adds a "Shadow" section for at most 10 tickers of the mail.
Phase 2b: the close run also advances three PAPER portfolios (no money,
experiments/forward_paper.py -> logs/forward/); the Shadow section shows one
line with their equity, as of the previous processed close.
  FINNHUB_API_KEY     - headlines (without it the news fields are N/A)

Usage:
    python mega_cap_alert.py
    python mega_cap_alert.py --dry-run           # print the email; send nothing, write no log
    ALERT_DRY_RUN=1 python mega_cap_alert.py     # same as --dry-run
    ALERT_NO_CLAUDE=1 ...                        # skip the Claude section (faster tests)
    ALERT_RUN=close ...                          # also write the verdict + scan logs (as the close run does)
"""

import os
import sys
import time
import smtplib
from email.mime.text import MIMEText
from datetime import datetime, timedelta, timezone

import pandas as pd     # used by _diagnose_exclusion (was missing: NameError on a rare path)

from ticker_provider import get_tickers
from sector_lookup import get_sectors_and_caps
from data_engine import download_sp500_data
import scorer_mr
import claude_review
from experiments.shadow import collect, mail, scan_log
from experiments import forward_paper

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG — edit this
# ─────────────────────────────────────────────────────────────────────────────
ALERT_SCORE_THRESHOLD = 6.5     # <-- mega-cap section: minimum score to include
ALERT_CAP_TIERS       = [4,5]     # <-- mega-cap section: e.g. [4, 5] for Mega + Ultra Mega
                                 #     See scorer_mr.CAP_TIERS / CAP_TIER_LABELS.
WATCHLIST              = ["BABA", "V","UNH","GOOG","AMZN","NFLX","EBAY","AVGO","VT","COPX","IEMG"]   # <-- always-shown tickers, any yfinance symbol
UNIVERSE               = "sp500"
DATA_FOLDER            = "data"
FUNDAMENTALS           = True     # <-- False turns the fundamentals cards off
FUNDAMENTALS_BUDGET_S  = 480      # stop analysing after 8 min (job timeout is 40)
REGIME_LINE            = True     # <-- market regime line at the top of the mail
CLAUDE_COMMENTARY      = True     # <-- Claude section at the end (see claude_review.py)
LOG_RUNS               = ["close"]  # which runs write logs/claude_log.jsonl + logs/scans/ (ALERT_RUN env var)
SHADOW                 = True     # <-- shadow layer: scan log + context section
SHADOW_BUDGET_S        = 420      # max time for the scan-log shadow fetches
SHADOW_MAIL_BUDGET_S   = 150      # max time for the fetches the mail waits for
SCRIPT_BUDGET_S        = 1800     # scan-log fetches stop here (job timeout is 40 min)
SHADOW_MAIL_TICKERS    = 10       # context in the mail for at most this many tickers
# ─────────────────────────────────────────────────────────────────────────────


_CLOSES: dict = {}                  # {ticker: Close series} of the data already downloaded
_STARTED = time.time()


def _dry_run() -> bool:
    return "--dry-run" in sys.argv[1:] or bool(os.environ.get("ALERT_DRY_RUN"))


def _keep_closes(data, scored: list[dict]) -> None:
    for s in scored:
        _CLOSES[s["ticker"]] = data[s["ticker"]]["Close"].dropna()


def _in_target_tiers(market_cap: float, tiers: list[int]) -> bool:
    """True if market_cap falls inside ANY of the requested tiers."""
    for tier in tiers:
        lo, hi = scorer_mr.CAP_TIERS.get(tier, (0, float("inf")))
        if lo <= market_cap < hi:
            return True
    return False


def _fmt(val, fmt: str, default: str = "N/A") -> str:
    """Safely formats a value that might be None (e.g. missing indicator,
    or not enough history yet for a newly-listed ticker)."""
    if val is None:
        return default
    return format(val, fmt)


def get_mega_cap_alerts() -> list[dict]:
    """Section 1: tier-filtered, threshold-gated. Returns [] if nothing qualifies."""
    all_tickers = get_tickers(UNIVERSE)
    sectors, market_caps = get_sectors_and_caps(
        all_tickers, folder_path=DATA_FOLDER, universe_name=UNIVERSE,
    )

    mega_tickers = [
        t for t in all_tickers
        if market_caps.get(t) is not None and _in_target_tiers(market_caps[t], ALERT_CAP_TIERS)
    ]
    print(f"   [Mega-cap] {len(mega_tickers)} tickers match tiers {ALERT_CAP_TIERS}")

    if not mega_tickers:
        return []

    universe_tag = "_".join(str(t) for t in sorted(ALERT_CAP_TIERS))
    data = download_sp500_data(
        mega_tickers,
        folder_path=DATA_FOLDER,
        universe_name=f"{UNIVERSE}_tiers{universe_tag}",
    )
    if data is None or data.empty:
        print("   [Mega-cap] ⚠️ Data download failed — skipping this section.")
        return []

    # NOTE: no cap_tier= passed to compute_scores() — the ticker list is
    # ALREADY filtered to the requested tier(s) above, since compute_scores()
    # only supports one tier at a time. Passing the pre-filtered `data` is enough.
    scored = scorer_mr.compute_scores(
        data           = data,
        sectors        = sectors,
        market_caps    = market_caps,
        top_n          = len(mega_tickers),
        max_per_sector = len(mega_tickers),
        min_score      = ALERT_SCORE_THRESHOLD,
        verbose        = False,
    )
    print(f"   [Mega-cap] {len(scored)} ticker(s) scored >= {ALERT_SCORE_THRESHOLD}")
    _keep_closes(data, scored)
    return scored


def _diagnose_exclusion(ticker: str, data) -> str:
    """
    With RSI/volume hard filters disabled for the watchlist (see
    get_watchlist_scores), the only way a ticker can still be missing is a
    genuine data problem: not found, or not enough history to compute
    anything (~63 trading days minimum — this floor can't be bypassed,
    without it the indicators would just be NaN).
    """
    try:
        df = data[ticker].dropna(subset=["Close"])
    except (KeyError, TypeError):
        return "no data (yfinance couldn't find this ticker)"

    min_needed = max(scorer_mr.BB_PERIOD, scorer_mr.MR_PERIOD // 4, scorer_mr.RSI_PERIOD) + 5
    if len(df) < min_needed:
        return f"insufficient history ({len(df)} days, need {min_needed}+)"

    price = df["Close"].iloc[-1]
    if price <= 0 or pd.isna(price):
        return "invalid price data"

    return "unknown (check manually — unexpected)"


def get_watchlist_scores() -> tuple[list[dict], list[tuple[str, str]]]:
    """Section 2: fixed tickers, ALWAYS returned regardless of score, RSI,
    or volume — the only thing that can still exclude a ticker here is a
    genuine data problem (see _diagnose_exclusion). Unlike the mega-cap
    section, this one bypasses every hard filter on purpose."""
    if not WATCHLIST:
        return [], []

    sectors, market_caps = get_sectors_and_caps(
        WATCHLIST, folder_path=DATA_FOLDER, universe_name="custom_watchlist",
    )
    data = download_sp500_data(
        WATCHLIST, folder_path=DATA_FOLDER, universe_name="custom_watchlist",
    )
    if data is None or data.empty:
        print("   [Watchlist] ⚠️ Data download failed — skipping this section.")
        return [], [(t, "data download failed") for t in WATCHLIST]

    scored = scorer_mr.compute_scores(
        data           = data,
        sectors        = sectors,
        market_caps    = market_caps,
        top_n          = len(WATCHLIST),
        max_per_sector = len(WATCHLIST),
        min_score      = -999,        # show every ticker, regardless of score
        rsi_max        = 999,         # disable RSI hard filter — show even overbought names
        min_avg_volume = 0,           # disable volume hard filter
        verbose        = False,
    )
    _keep_closes(data, scored)
    scored_tickers = {s["ticker"] for s in scored}
    missing = [(t, _diagnose_exclusion(t, data)) for t in WATCHLIST if t not in scored_tickers]
    print(f"   [Watchlist] {len(scored)}/{len(WATCHLIST)} tickers scored"
          + (f" — missing: {', '.join(f'{t} ({r})' for t, r in missing)}" if missing else ""))
    return scored, missing


def get_fundamentals_cards(tickers: list[str]) -> dict:
    """
    {ticker: QuickSnapshot} for as many tickers as the time budget allows.
    Returns {} — never raises — if anything at all is wrong, so the email
    always goes out.
    """
    if not FUNDAMENTALS or not tickers:
        return {}
    if not os.environ.get("DATABASE_URL"):
        print("   [Fundamentals] ⚠️ DATABASE_URL not set — skipping cards.")
        return {}
    try:
        from db import get_engine
        from valuation.quick import quick_snapshot
        engine = get_engine()
    except Exception as e:
        print(f"   [Fundamentals] ⚠️ unavailable ({type(e).__name__}: {e}) — skipping cards.")
        return {}

    out, t0 = {}, time.time()
    for t in dict.fromkeys(tickers):                       # unique, keep order
        if time.time() - t0 > FUNDAMENTALS_BUDGET_S:
            print(f"   [Fundamentals] ⏱️ time budget reached — {len(out)}/{len(tickers)} analysed.")
            break
        try:
            out[t] = quick_snapshot(t, engine)
        except Exception as e:                             # quick_snapshot shouldn't raise; belt and braces
            print(f"   [Fundamentals] {t}: {type(e).__name__}: {e}")
    print(f"   [Fundamentals] {len(out)} ticker(s) analysed in {time.time() - t0:.0f}s")
    return out


def get_regime() -> tuple[list[str], dict]:
    """
    Regime line for the top of the mail + the same numbers as a dict for the log.
    Breadth is OFF (universe_data=None): this script only downloads the
    mega-cap tiers, and "% above SMA200" of ~50 giants is not market breadth.
    Composite = VIX + slope + dispersion (max 3.5 instead of 4.0).
    Never raises: any problem -> one "μη διαθέσιμο" line.
    """
    if not REGIME_LINE:
        return [], {}
    try:
        from regime_detector import RegimeDetector
        now = datetime.now()
        rd = RegimeDetector().load(
            start=(now - timedelta(days=450)).strftime("%Y-%m-%d"),  # SMA200 + slope need ~220 trading days
            end=(now + timedelta(days=1)).strftime("%Y-%m-%d"),      # yfinance's end is exclusive
            universe_data=None,
        )
        c = rd.get_components().iloc[-1]
        info = {k: c.get(k) for k in ("regime", "raw_regime", "vix", "slope", "dispersion")}
        emoji = {"bull": "🟢", "neutral": "🟡", "bear": "🔴"}.get(info["regime"], "⚪")
        lines = [f"Regime: {emoji} {info['regime']}  (VIX {info['vix']} · "
                 f"SMA200 slope {info['slope']}% · Dispersion RSP-SPY {info['dispersion']}%)"]
        if info["raw_regime"] != info["regime"]:
            lines.append(f"⏳ σήμα αλλαγής → {info['raw_regime']} (δεν επιβεβαιώθηκε ακόμα)")
        print(f"   [Regime] {info}")
        return lines + [""], info
    except Exception as e:
        print(f"   [Regime] ⚠️ {type(e).__name__}: {e}")
        return [f"Regime: μη διαθέσιμο ({type(e).__name__})", ""], {}


def _scan_universe() -> tuple[list[dict], str, datetime, pd.DataFrame]:
    """Top 60 of the whole S&P 500, the date of the last price bar, download time, the prices."""
    prices_at = datetime.now(timezone.utc)
    data = download_sp500_data(
        get_tickers(UNIVERSE), folder_path=DATA_FOLDER, universe_name=f"scanlog_{UNIVERSE}",
    )
    scored = scan_log.top_of_scan(data)
    _keep_closes(data, scored)
    return scored, data.index.max().strftime("%Y-%m-%d"), prices_at, data


def _collect(tickers: list[str], asof: str | None, budget_s: float) -> tuple[dict, dict]:
    """Shadow values for `tickers`; never raises."""
    try:
        t0 = time.time()
        day = datetime.strptime(asof, "%Y-%m-%d").date() if asof else datetime.now().date()
        shadow, headlines = collect.collect(
            tickers, _CLOSES, day, scan_log.INSIDER_CACHE_DIR,
            budget_s=budget_s, save=not _dry_run(),
        )
        failed = sum(1 for r in shadow.values() if r["shadow_errors"])
        print(f"   [Shadow] {len(shadow)} ticker(s) in {time.time() - t0:.0f}s, {failed} with errors")
        return shadow, headlines
    except Exception as e:
        print(f"   [Shadow] ⚠️ {type(e).__name__}: {e}")
        return {}, {}


def get_shadow(mega_scored: list[dict], watchlist_scored: list[dict]) -> tuple[list[str], dict, dict]:
    """Context for the mail: (tickers, {ticker: values}, {ticker: headlines})."""
    if not SHADOW:
        return [], {}, {}
    by_score = lambda rows: [s["ticker"] for s in sorted(rows, key=lambda x: -x["composite_score"])]
    in_mail = list(dict.fromkeys(by_score(mega_scored) + by_score(watchlist_scored)))
    in_mail = in_mail[:SHADOW_MAIL_TICKERS]
    # trading day of the prices, not the run's UTC date: a late close run must not
    # count filings of the next day (these values are reused in the scan log)
    asof = max((c.index.max() for c in _CLOSES.values()), default=None)
    values, headlines = _collect(in_mail, asof and asof.strftime("%Y-%m-%d"), SHADOW_MAIL_BUDGET_S)
    return (in_mail if values else []), values, headlines


def update_forward(data: pd.DataFrame, prices_at: datetime) -> None:
    """Advance the paper portfolios with the scan's prices; never raises."""
    try:
        universe = list(data.columns.get_level_values(0).unique())
        # SPY (calendar + benchmark) and held names that left the index
        extra = sorted(({forward_paper.BENCHMARK} | forward_paper.held_tickers()) - set(universe))
        if extra:
            more = download_sp500_data(extra, folder_path=DATA_FOLDER, universe_name="forward_extra")
            data = pd.concat([data, more], axis=1).sort_index()
        states = forward_paper.update(data, universe, prices_at, write=not _dry_run())
        for name, st in states.items():
            print(f"   [Forward] {name}: up to {st['last_processed']}, {len(st['positions'])} positions, "
                  f"{len(st['pending'])} orders, cash {st['capital']:,.0f}"
                  + (" (dry run: NOT written)" if _dry_run() else ""))
    except Exception as e:
        print(f"   [Forward] ⚠️ update failed: {type(e).__name__}: {e}")


def write_scan_log(fetched: dict, run_tag: str) -> None:
    """
    Top 60 of the S&P 500 -> logs/scans/. Runs AFTER the mail, so it can never
    delay it. `fetched` = shadow values the mail already has (not fetched again).
    """
    if not SHADOW or not (run_tag in LOG_RUNS or _dry_run()):
        return
    try:
        scan, bar_date, prices_at, data = _scan_universe()
        update_forward(data, prices_at)
        symbols = [s["ticker"] for s in scan]
        left = SCRIPT_BUDGET_S - (time.time() - _STARTED)
        shadow, _ = _collect([t for t in symbols if t not in fetched], bar_date,
                             max(0, min(SHADOW_BUDGET_S, left)))
        # same cache file as the mega-cap section: already looked up today
        sectors, caps = get_sectors_and_caps(symbols, folder_path=DATA_FOLDER, universe_name=UNIVERSE)
        table = scan_log.build_table(scan, sectors, caps, {**shadow, **fetched},
                                     trade_date=bar_date, prices_at=prices_at)
        if _dry_run():
            print(f"   [Shadow] dry run: scan log NOT written ({len(table)} rows, "
                  f"{len(table.columns)} columns, trade date {bar_date}, "
                  f"market closed {scan_log.market_closed(bar_date, prices_at)})")
        else:
            path = scan_log.write_scan(table, bar_date)
            print(f"   [Shadow] scan log -> {path or 'already written for ' + bar_date}")
    except Exception as e:
        print(f"   [Shadow] ⚠️ scan log failed: {type(e).__name__}: {e}")


def main():
    now_str = datetime.now().strftime("%d/%m/%Y %H:%M")
    print(f"🔍 Alert check — {now_str}")

    mega_scored = get_mega_cap_alerts()
    watchlist_scored, watchlist_missing = get_watchlist_scores()

    run_tag = os.environ.get("ALERT_RUN", "manual")

    if not mega_scored and not watchlist_scored:
        print("   Nothing to report — no email sent.")
        write_scan_log({}, run_tag)
        return

    shadow = get_shadow(mega_scored, watchlist_scored)
    try:
        cards = get_fundamentals_cards([s["ticker"] for s in mega_scored] +
                                       [s["ticker"] for s in watchlist_scored])
        regime_lines, regime_info = get_regime()
        send_email(mega_scored, watchlist_scored, watchlist_missing, now_str, cards,
                   regime_lines=regime_lines, regime_info=regime_info, shadow=shadow)
    finally:
        write_scan_log(shadow[1], run_tag)


def _format_ticker_block(s: dict) -> list[str]:
    """Formats one ticker's full indicator breakdown — shared by both sections."""
    pcr_str  = f"PCR={s['pcr_volume']:.1f}({s['s_pcr']:.0f})" if s.get("has_pcr") else "PCR=N/A"
    rr_str   = f"{s['rr_ratio']:.1f}x" if s.get("rr_ratio") else "N/A"
    # ETFs have no marketCap in yfinance (they use totalAssets instead) —
    # market_cap comes back None for them, so this must be handled safely
    # or the whole email crashes the moment an ETF makes it into either section.
    mcap_str = f"${s['market_cap']/1e9:,.0f}B" if s.get("market_cap") else "Cap: N/A"

    return [
        f"{s['ticker']}  Score: {s['composite_score']:.1f}  {s['setup']}  "
        f"{mcap_str} ({s['cap_tier_label']})  [{s['sector']}]",
        f"  RSI={s['rsi']:.0f}({s['s_rsi']:.0f})   "
        f"BB%={_fmt(s['pct_b'], '.2f')}({s['s_bb']:.0f})   "
        f"Z={_fmt(s['z_score'], '+.2f')}({s['s_mr']:.0f})   "
        f"{pcr_str}",
        f"  StochRSI_K={s['stoch_k']:.2f}({s['s_stochrsi']:.0f})   "
        f"Williams%R={s['williams_r']:.0f}({s['s_williams']:.0f})   "
        f"ATR_Pct={s['atr_percentile']:.0f}% {s['atr_pct_label']}   "
        f"VolRatio={s['vol_ratio']:.1f}x",
        f"  Price: ${s['price']}   ATR: ${s['atr']}   "
        f"Entry: ${s['entry_low']}-${s['entry_high']}   "
        f"Stop: ${s['stop_loss']}   T2: ${s['target_2']}   R/R: {rr_str}   "
        f"AvgVol: {s['avg_volume_m']}M",
        "",
    ]


def hype_block(name: str) -> list[str]:
    """
    A ready-made text block from the trend ("hype") scanner, written by an earlier
    workflow step into $HYPE_DIR. Without HYPE_DIR the mail is exactly as before.
    Τμήμα του trend scanner: αν λείπει, το mail του MR φεύγει κανονικά.
    """
    folder = os.environ.get("HYPE_DIR")
    if not folder:
        return []
    try:
        with open(os.path.join(folder, f"{name}.txt"), encoding="utf-8") as f:
            return f.read().splitlines() + [""]
    except OSError:
        return [f"(Hype: η ενότητα '{name}' δεν είναι διαθέσιμη σήμερα.)", ""]


def send_email(
    mega_scored:        list[dict],
    watchlist_scored:   list[dict],
    watchlist_missing:  list[tuple[str, str]],
    now_str:            str,
    cards:              dict | None = None,
    regime_lines:       list[str] | None = None,
    regime_info:        dict | None = None,
    shadow:             tuple[list[str], dict, dict] | None = None,
) -> None:
    cards = cards or {}
    shadow_tickers, shadow_values, headlines = shadow or ([], {}, {})
    try:
        from valuation.quick import format_card, format_line, legend
    except Exception:
        format_card = format_line = legend = None
        cards = {}

    def _card(s: dict, full: bool) -> list[str]:
        """Fundamentals lines for one ticker; [] on any problem."""
        ticker = s["ticker"]
        if ticker not in cards:
            return ["  📊 Θεμελιώδη: παραλείφθηκαν (όριο χρόνου)"] if (full and FUNDAMENTALS and cards) else []
        try:
            snap = cards[ticker]
            # the scorer already knows the sector: more reliable than guessing
            # "bank" from missing EBIT/capex (SCHW, for one, has a capex tag)
            if s.get("sector") == "Financial Services":
                snap.financial = True
            return format_card(snap) if full else format_line(snap)
        except Exception:
            return []

    lines = [f"Daily Alert — {now_str}"] + (regime_lines or [""])
    lines.extend(hype_block("market"))

    lines.append("═" * 50)
    lines.append(f"MEGA-CAP ALERTS (score >= {ALERT_SCORE_THRESHOLD}, tiers {ALERT_CAP_TIERS})")
    lines.append("═" * 50)
    if mega_scored:
        for s in mega_scored:
            block = _format_ticker_block(s)          # ends with a blank line
            lines.extend(block[:-1] + _card(s, full=True) + [""])
    else:
        lines.append("No qualifying mega-cap opportunities today.")
        lines.append("")

    lines.extend(hype_block("hype"))

    if WATCHLIST:
        lines.append("═" * 50)
        lines.append("WATCHLIST (always shown, regardless of score)")
        lines.append("═" * 50)
        for s in sorted(watchlist_scored, key=lambda x: -x["composite_score"]):
            block = _format_ticker_block(s)
            lines.extend(block[:-1] + _card(s, full=False) + [""])
        if watchlist_missing:
            lines.append("Not scored (reason shown per ticker):")
            for ticker, reason in watchlist_missing:
                lines.append(f"  {ticker}: {reason}")
            lines.append("")

    # ── Shadow: its own section, observation only ──
    try:
        lines.extend(mail.section(shadow_tickers, shadow_values, headlines))
    except Exception as e:
        print(f"   [Shadow] ⚠️ mail section failed: {type(e).__name__}: {e}")
    if SHADOW:
        try:
            forward = forward_paper.mail_line()
            lines.extend(([] if shadow_tickers else list(mail.HEADER)) + [forward, ""])
        except Exception as e:
            print(f"   [Forward] ⚠️ mail line failed: {type(e).__name__}: {e}")

    # ── Claude: reads the mail as written so far, comments, gives verdicts ──
    if CLAUDE_COMMENTARY:
        claude_lines, verdicts = claude_review.review(
            "\n".join(lines), legend() if (cards and legend) else None)
        lines.extend(claude_lines)
        run_tag = os.environ.get("ALERT_RUN", "manual")
        if run_tag in LOG_RUNS and mega_scored and claude_lines and not _dry_run():
            try:
                claude_review.append_log(verdicts, mega_scored, regime_info or {},
                                         cards, run_tag, context=shadow_values)
            except Exception as e:      # a log problem must never stop the mail
                print(f"   [Claude] ⚠️ log failed: {type(e).__name__}: {e}")

    if cards and legend:
        lines.append("─" * 50)
        lines.extend(legend())
        lines.append("")
    lines.append("─" * 50)
    lines.append("Generated automatically by mega_cap_alert.py")

    body = "\n".join(lines)

    if _dry_run():
        print("\n" + "=" * 70 + "\n" + body + "\n" + "=" * 70)
        print("   (dry run — email NOT sent)")
        return

    gmail_user  = os.environ["GMAIL_USER"]
    app_pw      = os.environ["GMAIL_APP_PASSWORD"]
    recipient   = os.environ.get("ALERT_RECIPIENT", gmail_user)

    subject_bits = []
    if mega_scored:
        subject_bits.append(f"{len(mega_scored)} mega-cap")
    if WATCHLIST:
        subject_bits.append(f"{len(watchlist_scored)} watchlist")
    subject = "📊 Daily Alert: " + ", ".join(subject_bits)

    msg = MIMEText(body)
    msg["Subject"] = subject
    msg["From"]    = gmail_user
    msg["To"]      = recipient

    with smtplib.SMTP_SSL("smtp.mail.yahoo.com", 465) as server:
        server.login(gmail_user, app_pw)
        server.send_message(msg)

    print("   ✅ Email sent.")


if __name__ == "__main__":
    main()
