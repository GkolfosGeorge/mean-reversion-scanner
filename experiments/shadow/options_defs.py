"""
Shadow options features, schema opt_v1.
Pure functions (Phase 4a reuses them on the local archive) + one live fetch.

Definitions, all on ONE expiry = the nearest with >= 7 calendar days:
  atm_iv        mean IV of the call and the put at the strike nearest to spot
  implied_move  atm_iv * sqrt(days / 365)   (IV-based: bid/ask are often 0 after the close)
  pcr_oi/volume sum(puts) / sum(calls)
  skew          IV(put ~5% OTM) - IV(call ~5% OTM)
Every IV comes from a contract with bid > 0 and ask > 0 (without a quote
yfinance returns placeholders like 0.0156) whose strike is within 2.5% of spot
from the target.
  iv_minus_rv   atm_iv - annualised std of the last 20 daily log returns

Schema opt_v2 (columns shadow_opt_v2_*; v1 is unchanged, same series as before):
  expiry        the one nearest to 30 calendar days, within 20-45
  liquidity     only contracts with open interest > 0 and bid > 0, for IV and PCR
  IV            Black-76 on the mid (bid+ask)/2, forward from put-call parity at
                the strike nearest to spot (spot itself if there is no pair), no
                discounting. Where the mid cannot be inverted (no ask, price out
                of bounds) yfinance's IV is used; iv_source says which.
"""

from __future__ import annotations

import math
import time
from datetime import date

import numpy as np
import pandas as pd

SCHEMA = "opt_v1"
MIN_DAYS = 7
OTM = 0.05
STRIKE_TOL = 0.025
IV_RANGE = (0.01, 5.0)          # yfinance returns ~0.00001 for dead quotes
RV_WINDOW = 20

KEYS = ("expiry", "days", "atm_iv", "implied_move", "pcr_oi", "pcr_volume",
        "iv_put5", "iv_call5", "skew", "iv_minus_rv")


SCHEMA_V2 = "opt_v2"
TARGET_DAYS_V2 = 30
DAYS_RANGE_V2 = (20, 45)
KEYS_V2 = (*KEYS, "iv_source")


def empty() -> dict:
    return {k: np.nan for k in KEYS}


def empty_v2() -> dict:
    return {k: np.nan for k in KEYS_V2}


# Yahoo can start refusing the options endpoint in the middle of a run (seen on
# GitHub Actions, after ~500 .info calls). yfinance does not raise then: it just
# returns no expiries. A new session + cookie + crumb is tried, with backoff.
BACKOFF_S = (5, 20, 60)
_resets_failed = 0


def reset_yahoo_session() -> None:
    from yfinance import cache
    from yfinance.data import YfData, new_session

    try:        # otherwise the same cookie is loaded back from disk
        cache.get_cookie_cache().store("curlCffi", None)
    except Exception:
        pass
    data = YfData()
    data._set_session(new_session())
    data._crumb = data._cookie = None


def _http_status(ticker: str) -> int | None:
    """What Yahoo answers to the options request; only for the error code."""
    from yfinance.data import YfData

    try:
        return int(YfData().get(
            url=f"https://query2.finance.yahoo.com/v7/finance/options/{ticker}").status_code)
    except Exception:
        return None


def expirations(ticker: str):
    """
    (yf.Ticker, expiry dates). Raises LookupError("no expiry http<status>") when
    there are none. After len(BACKOFF_S) failed resets in a row no more are tried
    until a request succeeds again, so a blocked run costs at most ~85 s.
    """
    global _resets_failed
    import yfinance as yf

    t = yf.Ticker(ticker)
    exps = t.options
    while not exps and _resets_failed < len(BACKOFF_S):
        time.sleep(BACKOFF_S[_resets_failed])
        reset_yahoo_session()
        t = yf.Ticker(ticker)
        exps = t.options
        if not exps:
            _resets_failed += 1
    if not exps:
        status = _http_status(ticker)
        raise LookupError("no expiry" if status is None else f"no expiry http{status}")
    _resets_failed = 0
    return t, exps


def pick_expiry_v2(expirations, today: date) -> tuple[str, int] | None:
    lo, hi = DAYS_RANGE_V2
    days = [((date.fromisoformat(e) - today).days, e) for e in expirations]
    inside = [(abs(d - TARGET_DAYS_V2), d, e) for d, e in days if lo <= d <= hi]
    if not inside:
        return None
    _, d, e = min(inside)
    return e, d


def liquid(chain: pd.DataFrame) -> pd.DataFrame:
    return chain[(chain["openInterest"].fillna(0) > 0) & (chain["bid"] > 0)]


def _black76(forward: float, strike: float, t: float, vol: float, is_call: bool) -> float:
    """Undiscounted option price on a forward."""
    cdf = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    d1 = (math.log(forward / strike) + 0.5 * vol * vol * t) / (vol * math.sqrt(t))
    call = forward * cdf(d1) - strike * cdf(d1 - vol * math.sqrt(t))
    return call if is_call else call - forward + strike


def implied_vol(price: float, forward: float, strike: float, t: float, is_call: bool) -> float:
    """Bisection; NaN when no volatility in IV_RANGE gives this price."""
    lo, hi = IV_RANGE
    if not (_black76(forward, strike, t, lo, is_call) < price < _black76(forward, strike, t, hi, is_call)):
        return np.nan
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _black76(forward, strike, t, mid, is_call) < price else (lo, mid)
    return 0.5 * (lo + hi)


def _forward(calls: pd.DataFrame, puts: pd.DataFrame, spot: float) -> float:
    """C - P = F - K on the quoted pair nearest to spot (within STRIKE_TOL)."""
    quoted = lambda c: c[c["ask"] >= c["bid"]].set_index("strike")[["bid", "ask"]].mean(axis=1)
    diff = (quoted(calls) - quoted(puts)).dropna()
    diff = diff[np.abs(diff.index - spot) <= spot * STRIKE_TOL]
    if diff.empty:
        return spot
    k = min(diff.index, key=lambda x: abs(x - spot))
    return float(k + diff.loc[k])


def _iv_v2(chain: pd.DataFrame, target: float, max_gap: float, forward: float,
           t: float, is_call: bool) -> tuple[float, str | None]:
    """(IV, "mid" | "yahoo" | None) of the liquid strike nearest to `target`."""
    if chain.empty:
        return np.nan, None
    gap = (chain["strike"] - target).abs()
    i = gap.idxmin()
    if gap.loc[i] > max_gap:
        return np.nan, None
    row = chain.loc[i]
    if row["ask"] >= row["bid"]:
        iv = implied_vol((row["bid"] + row["ask"]) / 2, forward, row["strike"], t, is_call)
        if not math.isnan(iv):
            return iv, "mid"
    iv = row["impliedVolatility"]
    return (float(iv), "yahoo") if IV_RANGE[0] <= iv <= IV_RANGE[1] else (np.nan, None)


def features_v2(calls: pd.DataFrame, puts: pd.DataFrame, spot: float,
                days: int, rv: float = np.nan) -> dict:
    out = empty_v2()
    out["days"] = days
    calls, puts = liquid(calls), liquid(puts)
    t, tol = days / 365, spot * STRIKE_TOL
    fwd = _forward(calls, puts, spot)
    found = [_iv_v2(calls, spot, tol, fwd, t, True), _iv_v2(puts, spot, tol, fwd, t, False),
             _iv_v2(puts, spot * (1 - OTM), tol, fwd, t, False),
             _iv_v2(calls, spot * (1 + OTM), tol, fwd, t, True)]
    atm_ivs = [v for v, _ in found[:2] if not math.isnan(v)]
    atm = float(np.mean(atm_ivs)) if atm_ivs else np.nan
    out["atm_iv"] = atm
    out["implied_move"] = atm * math.sqrt(t)
    out["pcr_oi"] = _ratio(puts, calls, "openInterest")
    out["pcr_volume"] = _ratio(puts, calls, "volume")
    out["iv_put5"], out["iv_call5"] = found[2][0], found[3][0]
    out["skew"] = out["iv_put5"] - out["iv_call5"]
    out["iv_minus_rv"] = atm - rv
    sources = {s for _, s in found if s}
    if sources:
        out["iv_source"] = sources.pop() if len(sources) == 1 else "mixed"
    return out


def fetch_options_v2(ticker: str, closes: pd.Series, today: date | None = None,
                     retries: int = 2) -> dict:
    """Live yfinance. Raises on failure; the caller records the error."""
    today = today or date.today()
    for attempt in range(retries):
        try:
            t, exps = expirations(ticker)
            picked = pick_expiry_v2(exps, today)
            if picked is None:
                raise LookupError("no expiry")
            exp, days = picked
            chain = t.option_chain(exp)
            out = features_v2(chain.calls, chain.puts, float(closes.dropna().iloc[-1]),
                              days, realized_vol(closes))
            out["expiry"] = exp
            return out
        except LookupError:
            raise
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2)


def pick_expiry(expirations, today: date) -> tuple[str, int] | None:
    for exp in sorted(expirations):
        days = (date.fromisoformat(exp) - today).days
        if days >= MIN_DAYS:
            return exp, days
    return None


def _iv_at(chain: pd.DataFrame, target: float, max_gap: float) -> float:
    """IV of the quoted strike nearest to `target`; NaN if none is close enough."""
    if chain is None or chain.empty:
        return np.nan
    chain = chain[(chain["bid"] > 0) & (chain["ask"] > 0)]
    if chain.empty:
        return np.nan
    gap = (chain["strike"] - target).abs()
    i = gap.idxmin()
    if gap.loc[i] > max_gap:
        return np.nan
    iv = chain.loc[i, "impliedVolatility"]
    return float(iv) if IV_RANGE[0] <= iv <= IV_RANGE[1] else np.nan


def _ratio(puts: pd.DataFrame, calls: pd.DataFrame, col: str) -> float:
    c = calls[col].fillna(0).sum()
    return float(puts[col].fillna(0).sum() / c) if c > 0 else np.nan


def realized_vol(closes: pd.Series, window: int = RV_WINDOW) -> float:
    r = np.log(closes.dropna()).diff().dropna()
    if len(r) < window:
        return np.nan
    return float(r.iloc[-window:].std() * math.sqrt(252))


def features_from_chain(calls: pd.DataFrame, puts: pd.DataFrame, spot: float,
                        days: int, rv: float = np.nan) -> dict:
    out = empty()
    out["days"] = days
    tol = spot * STRIKE_TOL
    ivs = [v for v in (_iv_at(calls, spot, tol), _iv_at(puts, spot, tol)) if not math.isnan(v)]
    atm = float(np.mean(ivs)) if ivs else np.nan
    out["atm_iv"] = atm
    out["implied_move"] = atm * math.sqrt(days / 365)
    out["pcr_oi"] = _ratio(puts, calls, "openInterest")
    out["pcr_volume"] = _ratio(puts, calls, "volume")
    out["iv_put5"] = _iv_at(puts, spot * (1 - OTM), tol)
    out["iv_call5"] = _iv_at(calls, spot * (1 + OTM), tol)
    out["skew"] = out["iv_put5"] - out["iv_call5"]
    out["iv_minus_rv"] = atm - rv
    return out


def fetch_options(ticker: str, closes: pd.Series, today: date | None = None,
                  retries: int = 2) -> dict:
    """Live yfinance. Raises on failure; the caller records the error."""
    today = today or date.today()
    for attempt in range(retries):
        try:
            t, exps = expirations(ticker)
            picked = pick_expiry(exps, today)
            if picked is None:
                raise LookupError("no expiry")
            exp, days = picked
            chain = t.option_chain(exp)
            out = features_from_chain(chain.calls, chain.puts, float(closes.dropna().iloc[-1]),
                                      days, realized_vol(closes))
            out["expiry"] = exp
            return out
        except LookupError:
            raise
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2)
