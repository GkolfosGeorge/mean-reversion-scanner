# claude_review.py
"""
Claude commentary + verdict log for the daily mail (mega_cap_alert.py).

What it does, in three steps:

  1. review(body, ...)   sends the finished mail text to Claude Code
                         (`claude -p`, authenticated with the Claude Pro
                         subscription) together with the prompt in
                         prompts/claude_prompt_<version>.md. Claude may use
                         WebSearch for news; no other tool is allowed.
  2. parse_verdicts()    Claude ends its answer with a ```json block, one
                         verdict per mega-cap ticker. That block is cut out of
                         the mail text and parsed for the log.
  3. append_log()        one JSON line per mega-cap ticker in
                         logs/claude_log.jsonl: Claude's verdict + the numbers
                         of that moment (price, stop, T2, score, regime,
                         fundamentals, raw shadow context). A weekly script will later fill in
                         what happened next (5/10/20-day returns).

It is INFORMATION, not a filter: scores are never changed, and any failure
(no `claude` binary, timeout, usage limit, unparseable answer) just means
"no commentary" — the mail is always sent.

Auth:
  - GitHub Actions: secret CLAUDE_CODE_OAUTH_TOKEN (from `claude setup-token`)
  - Local (Windows): just be logged in once with `claude` -> /login
"""

import os
import re
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from experiments.shadow.mail import context_fields

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
PROMPT_VERSION    = "v2"      # bump when the prompt changes -> results stay separable in the log
CLAUDE_TIMEOUT_S  = 300       # hard stop for the whole Claude call (WebSearch included)
ALLOWED_TOOLS     = "WebSearch"   # WebFetch was not granted in -p mode (known permission issue) — revisit later
LOG_PATH          = Path("logs") / "claude_log.jsonl"
PROMPT_DIR        = Path(__file__).parent / "prompts"

VALID_VERDICTS = {"YES", "MAYBE", "NO"}
VALID_REASONS  = {"no_reason", "sector_wide", "fundamental_cause",
                  "earnings_soon", "macro", "other"}
# ─────────────────────────────────────────────────────────────────────────────


def build_prompt(body: str, legend_lines: list[str] | None = None) -> str:
    """Prompt file + fundamentals legend + the mail itself, as ONE text.
    It goes to Claude through stdin, not as a command-line argument: on
    Windows `claude` is a .cmd file and multi-line Greek arguments through
    cmd.exe break easily."""
    template = (PROMPT_DIR / f"claude_prompt_{PROMPT_VERSION}.md").read_text(encoding="utf-8")
    legend = "\n".join(legend_lines) if legend_lines else "(δεν είναι διαθέσιμο σήμερα)"
    return (template
            .replace("{{LEGEND}}", legend)
            .replace("{{TODAY}}", datetime.now().strftime("%d/%m/%Y"))
            + "\n\n=== ΤΟ ΣΗΜΕΡΙΝΟ MAIL ===\n" + body)


def run_claude(prompt: str) -> tuple[str | None, str | None]:
    """(answer, error). Never raises."""
    exe = shutil.which("claude")      # finds claude.cmd on Windows, claude on Linux
    if not exe:
        return None, "το Claude Code δεν είναι εγκατεστημένο"
    try:
        r = subprocess.run(
            [exe, "-p", "Follow the instructions in the input.",
             "--allowedTools", ALLOWED_TOOLS],
            input=prompt, capture_output=True, text=True,
            encoding="utf-8", timeout=CLAUDE_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return None, f"timeout ({CLAUDE_TIMEOUT_S}s)"
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"

    out = (r.stdout or "").strip()
    if r.returncode != 0 or not out:
        err = (r.stderr or out or "κενή απάντηση").strip().splitlines()
        return None, f"exit {r.returncode}: {err[-1][:150] if err else ''}"
    return out, None


_JSON_BLOCK = re.compile(r"```json\s*(.*?)```", re.DOTALL)


def parse_verdicts(answer: str) -> tuple[str, list[dict] | None]:
    """Cuts the LAST ```json block out of the answer.
    Returns (text for the mail, verdicts or None if parsing failed)."""
    blocks = list(_JSON_BLOCK.finditer(answer))
    if not blocks:
        return answer, None
    last = blocks[-1]
    text = (answer[:last.start()] + answer[last.end():]).strip()
    try:
        data = json.loads(last.group(1))
        if isinstance(data, dict):
            data = [data]
        clean = []
        for d in data:
            v = str(d.get("verdict", "")).upper()
            reason = str(d.get("reason", "")).lower()
            clean.append({
                "ticker":  str(d.get("ticker", "")).upper(),
                "verdict": v if v in VALID_VERDICTS else "INVALID",
                "reason":  reason if reason in VALID_REASONS else "other",
                "risk":    str(d.get("risk", ""))[:200],
            })
        return text, clean
    except Exception:
        return text, None


def review(body: str, legend_lines: list[str] | None = None) -> tuple[list[str], list[dict] | None]:
    """Mail lines for the Claude section + verdicts (None = failed / none)."""
    header = ["─" * 50, "🤖 ΣΧΟΛΙΟ CLAUDE", "─" * 50]
    if os.environ.get("ALERT_NO_CLAUDE"):
        return [], None
    try:
        prompt = build_prompt(body, legend_lines)
    except Exception as e:
        return header + [f"(Σχόλιο μη διαθέσιμο: prompt — {e})", ""], None

    answer, err = run_claude(prompt)
    if err:
        print(f"   [Claude] ⚠️ {err}")
        return header + [f"(Σχόλιο Claude μη διαθέσιμο σήμερα: {err})", ""], None

    text, verdicts = parse_verdicts(answer)
    print(f"   [Claude] ✅ {len(text)} chars, "
          f"{'no' if verdicts is None else len(verdicts)} verdict(s)")
    return header + text.splitlines() + [""], verdicts


def _card_fields(snap) -> dict:
    """Valuation verdict + health from the fundamentals card, if there is one."""
    out = {"card_verdict": None, "health": None}
    if snap is None:
        return out
    try:
        from valuation.quick import verdict, _health
        out["card_verdict"] = verdict(snap)[1]
        if snap.fscore:
            score, mx, _ = _health(snap)
            out["health"] = f"{score}/{mx}"
    except Exception:
        pass
    return out


def append_log(verdicts: list[dict] | None, mega_scored: list[dict],
               regime: dict, cards: dict, run_tag: str,
               context: dict | None = None) -> int:
    """One line per mega-cap ticker. Tickers Claude gave no verdict for are
    logged too (verdict MISSING / PARSE_ERROR) so gaps stay visible.
    Returns the number of lines written."""
    by_ticker = {v["ticker"]: v for v in (verdicts or [])}
    now = datetime.now()
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with LOG_PATH.open("a", encoding="utf-8") as f:
        for s in mega_scored:
            v = by_ticker.get(s["ticker"])
            if v is None:
                v = {"verdict": "PARSE_ERROR" if verdicts is None else "MISSING",
                     "reason": None, "risk": None}
            rec = {
                "date":     now.strftime("%Y-%m-%d"),
                "time":     now.strftime("%H:%M"),
                "run":      run_tag,
                "prompt_v": PROMPT_VERSION,
                "ticker":   s["ticker"],
                "tier":     s.get("cap_tier_label"),
                "sector":   s.get("sector"),
                "setup":    s.get("setup"),
                "score":    s.get("composite_score"),
                "price":    s.get("price"),
                "entry_low":  s.get("entry_low"),
                "entry_high": s.get("entry_high"),
                "stop":     s.get("stop_loss"),
                "t2":       s.get("target_2"),
                "verdict":  v["verdict"],
                "reason":   v["reason"],
                "risk":     v["risk"],
                **{f"regime_{k}": regime.get(k) for k in
                   ("regime", "raw_regime", "vix", "slope", "dispersion")},
                **_card_fields(cards.get(s["ticker"])),
                **context_fields((context or {}).get(s["ticker"])),
            }
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            n += 1
    print(f"   [Claude] 📝 {n} line(s) -> {LOG_PATH}")
    return n
