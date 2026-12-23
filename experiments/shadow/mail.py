"""The shadow section of the mail, and the raw values that go into claude_log.jsonl."""

from __future__ import annotations

import math

MAX_HEADLINES = 8

HEADER = ["─" * 50, "Shadow — μόνο παρατήρηση",
          "(δεν μπαίνει στο score, δεν φιλτράρει, δεν αλλάζει σειρά)", "─" * 50]


def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _f(v, fmt: str, scale: float = 1.0, unit: str = "") -> str:
    return "N/A" if _missing(v) else format(v * scale, fmt) + unit


def section(tickers: list[str], shadow: dict, headlines: dict) -> list[str]:
    if not tickers:
        return []
    lines = list(HEADER)
    for t in tickers:
        r = shadow.get(t, {})
        g = r.get
        cluster = g("shadow_ins_cluster_buy")
        expiry, v2 = g("shadow_opt_expiry"), g("shadow_opt_v2_expiry")
        lines += [
            t,
            f"  Options: ATM IV {_f(g('shadow_opt_atm_iv'), '.0f', 100, '%')} "
            f"(λήξη {'N/A' if _missing(expiry) else expiry}) · "
            f"implied move ±{_f(g('shadow_opt_implied_move'), '.1f', 100, '%')} · "
            f"PCR OI {_f(g('shadow_opt_pcr_oi'), '.2f')} · "
            f"skew put5−call5 {_f(g('shadow_opt_skew'), '+.1f', 100, ' μον.')}",
            f"  Options ~30ημ: ATM IV {_f(g('shadow_opt_v2_atm_iv'), '.0f', 100, '%')} "
            f"(λήξη {'N/A' if _missing(v2) else v2}) · "
            f"implied move ±{_f(g('shadow_opt_v2_implied_move'), '.1f', 100, '%')} · "
            f"PCR OI {_f(g('shadow_opt_v2_pcr_oi'), '.2f')} · "
            f"skew {_f(g('shadow_opt_v2_skew'), '+.1f', 100, ' μον.')}",
            f"  Insider 90ημ: αγορές P {_f(g('shadow_ins_n_buys'), '.0f')} "
            f"({_f(g('shadow_ins_n_buyers'), '.0f')} insiders, ${_f(g('shadow_ins_buy_value'), ',.0f')}) · "
            f"πωλήσεις ${_f(g('shadow_ins_sell_value'), ',.0f')} (θορυβώδες) · "
            f"cluster buy: {'N/A' if _missing(cluster) else ('ΝΑΙ' if cluster else 'όχι')}",
        ]
        n, total = g("shadow_news_relevant_n"), g("shadow_news_n")
        lines.append("  News 7ημ: " + ("N/A" if _missing(n) else
                     f"{int(n)} σχετικοί τίτλοι (από {int(total)} συνολικά)"))
        for h in headlines.get(t, [])[:MAX_HEADLINES]:
            title = " ".join(str(h["headline"]).split())[:160]
            lines.append(f"    - {h['published_at']:%d/%m} {h.get('source') or '?'}: {title}")
        lines.append("")
    return lines


def context_fields(row: dict | None) -> dict:
    """Raw context values for one log line; NaN becomes null."""
    return {k: (None if _missing(v) else v) for k, v in (row or {}).items()}
