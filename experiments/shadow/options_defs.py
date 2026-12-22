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


def empty() -> dict:
    return {k: np.nan for k in KEYS}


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
    import yfinance as yf

    today = today or date.today()
    for attempt in range(retries):
        try:
            t = yf.Ticker(ticker)
            picked = pick_expiry(t.options or [], today)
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
