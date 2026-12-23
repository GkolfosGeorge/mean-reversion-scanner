"""
Is a headline about THIS company? True when it names the ticker or the company.

  ticker   whole word, case-sensitive. One- and two-letter tickers (V, GS) only
           as $V, (V) or NYSE:V, otherwise every "A" or "IT" would match.
  company  yfinance name without the legal suffix ("Visa Inc." -> "Visa"),
           plus a short alias list; case-sensitive, so "price target" is not Target.

A keyword rule, not a classifier: it misses products ("iPhone") and can accept a
word used in its ordinary sense ("Visa rules"). Version rel_v1.
"""

from __future__ import annotations

import re

VERSION = "rel_v1"

# names headlines use that the legal name does not give
ALIASES = {
    "ABT": ("Abbott",), "AMZN": ("Amazon",), "BAC": ("BofA",), "BRK-B": ("Berkshire",),
    "C": ("Citi",), "COST": ("Costco",), "CSCO": ("Cisco",), "DELL": ("Dell",), "DIS": ("Disney",),
    "EBAY": ("eBay", "Ebay"), "GE": ("General Electric",), "GEV": ("Vernova",), "GILD": ("Gilead",),
    "GOOG": ("Google",), "GOOGL": ("Google",), "GS": ("Goldman",), "JPM": ("JPMorgan", "JP Morgan"),
    "LLY": ("Lilly",), "MA": ("MasterCard",), "META": ("Facebook",), "MRVL": ("Marvell",),
    "MU": ("Micron",), "NVDA": ("Nvidia",), "PG": ("P&G",), "PLTR": ("Palantir",),
    "PM": ("Philip Morris",), "QCOM": ("Qualcomm",), "SCHW": ("Schwab",), "TMO": ("Thermo Fisher",),
    "TMUS": ("T-Mobile",), "VZ": ("Verizon",), "XOM": ("Exxon",),
}
SAME_COMPANY = ({"GOOG", "GOOGL"},)
_SUFFIX = re.compile(
    r"(?:,?\s+(?:&\s*Co\.?|and Company|Incorporated|Inc\.?|Corporation|Corp\.?|Company|Co\.?|"
    r"Limited|Ltd\.?|plc|PLC|N\.V\.|S\.A\.|Holdings?|Group|Platforms|\(The\))|\.com)$")


def short_name(name: str) -> str:
    """'The Goldman Sachs Group, Inc.' -> 'Goldman Sachs'."""
    s = re.sub(r"^The\s+", "", (name or "").strip())
    while True:
        cut = _SUFFIX.sub("", s).rstrip(" ,&")
        if cut == s or not cut:
            return s
        s = cut


def company_name(ticker: str) -> str | None:
    """Live yfinance; None when it has no name."""
    import yfinance as yf

    info = yf.Ticker(ticker).info or {}
    return info.get("shortName") if not info.get("longName") else info["longName"]


def pattern(ticker: str, name: str) -> re.Pattern:
    symbols = {ticker, ticker.replace("-", ".")}
    symbols |= next((g for g in SAME_COMPANY if ticker in g), set())
    parts = []
    for s in map(re.escape, sorted(symbols)):
        if len(ticker) <= 2:
            parts += [rf"\${s}(?![\w])", rf"\({s}\)", rf"\b(?:NYSE|NASDAQ|Nasdaq):\s*{s}\b"]
        else:
            parts.append(rf"(?<![\w]){s}(?![\w])")
    for n in (short_name(name), *ALIASES.get(ticker, ())):
        if len(n) > 1:
            parts.append(rf"(?<![\w]){re.escape(n)}(?![\w])")
    return re.compile("|".join(parts))


def relevant(items: list[dict], ticker: str, name: str) -> list[dict]:
    rx = pattern(ticker, name)
    return [i for i in items if rx.search(i["headline"].replace("\u2019", "'"))]
