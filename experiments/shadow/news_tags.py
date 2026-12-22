"""
Deterministic headline tags, version tags_v1 (keyword rules, no LLM).
A headline can carry several tags; `other` only when none matches.
Phase 5a applies these same rules to the archive: do not edit in place,
a change means a new version.
"""

from __future__ import annotations

import re

VERSION = "tags_v1"

RULES = {
    "earnings": r"\bearnings\b|\bquarterly (results|report)\b|\bq[1-4] (results|report)\b"
                r"|\beps\b|\b(beats?|miss(es)?) (estimates|expectations)\b|\brevenue (beats?|miss(es)?)\b",
    "guidance": r"\bguidance\b|\boutlook\b|\bforecasts?\b|\bprofit warning\b"
                r"|\b(raises?|lowers?|cuts?|reaffirms?|withdraws?) (its )?(full[- ]year|fy\d*|annual)\b",
    "analyst_action": r"\bupgrad(e|es|ed)\b|\bdowngrad(e|es|ed)\b|\bprice target\b"
                      r"|\b(initiates?|reiterates?|maintains?) (coverage|rating|buy|sell|hold)\b"
                      r"|\banalysts?\b|\b(overweight|underweight|outperform|underperform)\b",
    "legal_regulatory": r"\blawsuits?\b|\bsued?\b|\bsues\b|\bprobe\b|\binvestigat\w*|\bantitrust\b|\bsettle(s|d|ment)?\b"
                        r"|\bregulator\w*|\bsec charges\b|\bdoj\b|\bftc\b|\bfda (rejects?|warning)\b"
                        r"|\bfine[ds]\b|\brecalls?\b|\bsubpoena\w*|\bcourt\b|\bruling\b",
    "m_and_a": r"\bacqui(re|res|red|sition|sitions)\b|\bmerger\b|\bmerge[sd]?\b|\btakeover\b"
               r"|\bbuyout\b|\bto buy\b|\bdivest\w*|\bspin[- ]?off\b|\bstake in\b",
    "management_change": r"\b(ceo|cfo|coo|chief \w+ officer|chair(man|woman)?|president)\b.{0,40}"
                         r"\b(steps? down|resign\w*|retires?|appoint\w*|names?|named|replac\w*|fired|ousted|hire[sd]?)\b"
                         r"|\b(names|appoints|hires|fires|ousts)\b.{0,30}\b(ceo|cfo|coo|chair)\b",
    "product_ops": r"\blaunch\w*|\bunveil\w*|\bpartnership\b|\bpartners with\b|\bcontract\b|\bdeal with\b"
                   r"|\blayoffs?\b|\bjob cuts\b|\bstrike\b|\boutage\b|\bproduction\b|\bsupply\b",
    "macro_sector": r"\bfed\b|\bfederal reserve\b|\binflation\b|\brate (cut|hike)s?\b|\btariffs?\b"
                    r"|\bsector\b|\bindustry\b|\bstock market\b|\bs&p 500\b|\bdow\b|\bnasdaq\b|\brecession\b",
}
TAGS = (*RULES, "other")
_COMPILED = {k: re.compile(v, re.IGNORECASE) for k, v in RULES.items()}


def tag_headline(headline: str) -> list[str]:
    hits = [k for k, rx in _COMPILED.items() if rx.search(headline or "")]
    return hits or ["other"]


def tag_counts(headlines) -> dict[str, int]:
    out = dict.fromkeys(TAGS, 0)
    for h in headlines:
        for t in tag_headline(h):
            out[t] += 1
    return out
