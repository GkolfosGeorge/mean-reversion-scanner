"""
Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).
All Sharpe ratios are per-period (NOT annualised): here monthly.

    SR0 = sqrt(V) * ((1-g) * Phi^-1(1-1/N) + g * Phi^-1(1-1/(N*e))),  g = Euler-Mascheroni
    DSR = Phi( (SR - SR0) * sqrt(T-1) / sqrt(1 - skew*SR + (kurt-1)/4 * SR^2) )

`kurt` is the RAW kurtosis (normal = 3). V = variance of the Sharpe ratios of the N trials.
DSR = probability that the true Sharpe is > 0 after correcting for N trials.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

EULER_GAMMA = 0.5772156649015329


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """SR0: expected maximum Sharpe among n_trials independent trials with zero true Sharpe."""
    if n_trials < 2:
        return 0.0
    g = EULER_GAMMA
    return math.sqrt(var_sr) * ((1 - g) * norm.ppf(1 - 1.0 / n_trials)
                                + g * norm.ppf(1 - 1.0 / (n_trials * math.e)))


def deflated_sharpe(sr: float, n_trials: int, var_sr: float, n_obs: int,
                    skew: float, kurt: float) -> dict:
    sr0 = expected_max_sharpe(n_trials, var_sr)
    denom = 1 - skew * sr + (kurt - 1) / 4.0 * sr ** 2
    if denom <= 0:
        return {"sr0": sr0, "dsr": float("nan"), "z": float("nan")}
    z = (sr - sr0) * math.sqrt(n_obs - 1) / math.sqrt(denom)
    return {"sr0": sr0, "z": z, "dsr": float(norm.cdf(z))}


def monthly_moments(returns) -> tuple[float, float, float, int]:
    """(monthly Sharpe, skew, raw kurtosis, T) of a return series, ddof=1 like the metrics module."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    m, s = r.mean(), r.std(ddof=1)
    z = (r - r.mean()) / r.std(ddof=0)
    return m / s, float((z ** 3).mean()), float((z ** 4).mean()), len(r)
