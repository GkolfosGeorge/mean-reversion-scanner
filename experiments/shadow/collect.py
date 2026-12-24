"""
Fetches the three shadow sources for a list of tickers. Every source is
non-fatal: a failure leaves NaN and a short code in `shadow_errors`.
Only exception TYPE names are recorded: messages can contain API keys (the
Finnhub URL carries the token) and these files are committed to a public repo.
"""

from __future__ import annotations

import contextlib
import io
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from experiments.shadow import insider, news_relevance, news_tags, options_defs

NEWS_DAYS = 7
RETRY_SLEEP_S = 2       # one retry for a failed news or insider request (WORK_PLAN 6.4)


def _code(source: str, e: Exception) -> str:
    detail = str(e) if isinstance(e, (LookupError, TimeoutError, ConnectionError)) \
        and re.fullmatch(r"no_cik|no expiry( http\d{3})?|no name|budget|sec_index|sec_filing", str(e)) \
        else type(e).__name__
    return f"{source}:{detail}"


def _retry_once(fetch, deadline: float):
    """fetch(), and once more on ConnectionError if there is time left."""
    try:
        return fetch()
    except ConnectionError:
        if time.time() + RETRY_SLEEP_S > deadline:
            raise
        time.sleep(RETRY_SLEEP_S)
        return fetch()


def _fetch_news(scanner, ticker: str) -> list:
    with contextlib.redirect_stdout(io.StringIO()):     # its warnings print the URL
        raw = scanner._fetch_ticker(ticker.replace("-", "."))
    time.sleep(scanner.sleep)
    if raw is None:
        raise ConnectionError("fetch")
    return raw


def _empty_row() -> dict:
    row = {f"shadow_opt_{k}": v for k, v in options_defs.empty().items()}
    row |= {f"shadow_ins_{k}": v for k, v in insider.empty().items()}
    row |= {f"shadow_opt_v2_{k}": v for k, v in options_defs.empty_v2().items()}
    row["shadow_news_n"] = np.nan
    row |= {f"shadow_news_{t}": np.nan for t in news_tags.TAGS}
    row["shadow_news_relevant_n"] = np.nan
    row |= {f"shadow_news_relevant_{t}": np.nan for t in news_tags.TAGS}
    row |= {"shadow_opt_v2_schema": options_defs.SCHEMA_V2,
            "shadow_news_relevant_schema": news_relevance.VERSION}
    row |= {"shadow_opt_schema": options_defs.SCHEMA, "shadow_ins_schema": insider.SCHEMA,
            "shadow_news_schema": news_tags.VERSION}
    return row


def recent_headlines(rows: list[dict], now: datetime) -> list[dict]:
    """Unique articles of the last 7 days, newest first. published_at is naive UTC."""
    cutoff = now - timedelta(days=NEWS_DAYS)
    seen, out = set(), []
    for r in rows:
        ts, key = r.get("published_at"), r.get("finnhub_id") or r.get("headline")
        if ts is None or not (cutoff <= ts <= now) or key in seen or not r.get("headline"):
            continue
        seen.add(key)
        out.append(r)
    return sorted(out, key=lambda r: r["published_at"], reverse=True)


def collect(tickers: list[str], closes: dict, asof: date, cache_dir: Path,
            budget_s: float = 420, save: bool = True) -> tuple[dict, dict]:
    """
    Returns ({ticker: shadow columns}, {ticker: RELEVANT headlines}).
    `tickers` in priority order: when the time budget runs out the last ones are
    left NaN. Order of sources: options, news, insider (the slow one).
    """
    tickers = list(dict.fromkeys(tickers))
    deadline = time.time() + budget_s
    rows = {t: _empty_row() for t in tickers}
    errors: dict[str, list] = {t: [] for t in tickers}
    headlines: dict[str, list] = {}

    for t in tickers:
        try:
            if time.time() > deadline:
                raise TimeoutError("budget")
            f = options_defs.fetch_options(t, closes[t])
            rows[t].update({f"shadow_opt_{k}": v for k, v in f.items()})
        except Exception as e:
            errors[t].append(_code("options", e))
        try:
            if time.time() > deadline:
                raise TimeoutError("budget")
            f = options_defs.fetch_options_v2(t, closes[t], asof)
            rows[t].update({f"shadow_opt_v2_{k}": v for k, v in f.items()})
        except Exception as e:
            errors[t].append(_code("options_v2", e))

    try:
        from news_scanner import NewsScanner
        scanner = NewsScanner(lookback_days=NEWS_DAYS)
    except Exception:
        scanner = None
    for t in tickers:
        if scanner is None:
            errors[t].append("news:no_api_key")
            continue
        try:
            if time.time() > deadline:
                raise TimeoutError("budget")
            raw = _retry_once(lambda: _fetch_news(scanner, t), deadline)
            items = recent_headlines(raw, datetime.now(timezone.utc).replace(tzinfo=None))
            rows[t]["shadow_news_n"] = len(items)
            rows[t].update({f"shadow_news_{k}": v for k, v in
                            news_tags.tag_counts(i["headline"] for i in items).items()})
        except Exception as e:
            errors[t].append(_code("news", e))
            continue
        try:        # without the name the count would be too low: leave it NaN
            name = news_relevance.company_name(t)
            if not name:
                raise LookupError("no name")
            headlines[t] = news_relevance.relevant(items, t, name)
            rows[t]["shadow_news_relevant_n"] = len(headlines[t])
            rows[t].update({f"shadow_news_relevant_{k}": v for k, v in
                            news_tags.tag_counts(i["headline"] for i in headlines[t]).items()})
        except Exception as e:
            errors[t].append(_code("news_relevant", e))

    try:
        cache = insider.load_cache(cache_dir)
    except Exception:
        cache = None
    new_rows: list = []
    for t in tickers:
        try:
            if cache is None:
                raise OSError("cache")
            f = _retry_once(lambda: insider.fetch_insider(t, asof, cache, new_rows, deadline), deadline)
            rows[t].update({f"shadow_ins_{k}": v for k, v in f.items()})
        except Exception as e:
            errors[t].append(_code("insider", e))
    if save:
        try:
            insider.save_delta(new_rows, cache_dir,
                               datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S"))
        except Exception as e:
            print(f"   [Shadow] ⚠️ insider cache not saved: {type(e).__name__}")

    for t in tickers:
        rows[t]["shadow_errors"] = ";".join(errors[t])
    return rows, headlines
