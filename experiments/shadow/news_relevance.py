"""
Is a headline about THIS company? True when it names the ticker or the company.

  ticker   whole word, case-sensitive. One- and two-letter tickers (V, GS) only
           as $V, (V) or NYSE:V, otherwise every "A" or "IT" would match.
  company  name without the legal suffix ("Visa Inc." -> "Visa"), plus a short
           alias list; case-sensitive, so "price target" is not Target. The name
           comes from the Wikipedia S&P 500 table (one request per run; yfinance
           refuses .info on GitHub Actions late in a run), else from yfinance.

A keyword rule, not a classifier: it misses products ("iPhone") and can accept a
word used in its ordinary sense ("Visa rules"). Version rel_v1.
"""

from __future__ import annotations

import re
from io import StringIO

import pandas as pd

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
    r"Limited|Ltd\.?|plc|PLC|N\.V\.|S\.A\.|Holdings?|Group|Platforms|\(The\)|\(Class [A-C]\))|\.com)$")


def short_name(name: str) -> str:
    """'The Goldman Sachs Group, Inc.' -> 'Goldman Sachs'."""
    s = re.sub(r"^The\s+", "", (name or "").strip())
    while True:
        cut = _SUFFIX.sub("", s).rstrip(" ,&")
        if cut == s or not cut:
            return s
        s = cut


_sp500: dict | None = None


def sp500_names() -> dict:
    """{yfinance ticker: company name}; {} if the page cannot be read."""
    global _sp500
    if _sp500 is None:
        try:
            import ticker_provider as tp

            page = tp._download_with_retry(tp.SOURCES["sp500"]["url"], headers=tp.HEADERS).text
            table = next(t for t in pd.read_html(StringIO(page))
                         if {"Symbol", "Security"} <= set(t.columns))
            _sp500 = {str(s).strip().replace(".", "-"): str(n).strip()
                      for s, n in zip(table["Symbol"], table["Security"])}
        except Exception:
            _sp500 = {}
    return _sp500


def company_name(ticker: str) -> str | None:
    """None when neither source has a name."""
    if name := sp500_names().get(ticker):
        return name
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
