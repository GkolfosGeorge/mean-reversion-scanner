# residual_reversal.py
"""
Residual Reversal — "deep" mode for the MR scanner (A/B test phase)
═════════════════════════════════════════════════════════════════════════════
IDEA: score each stock on its RESIDUAL price, i.e. the part of its move that
the market (SPY) and its own sector do NOT explain. A stock that fell 10%
while SPY fell 10% has a residual move of ~0% and is not "oversold" on its
own merits; a stock that fell 10% while SPY and its sector were flat has a
residual move of ~-10%.

DEEP MODE: every indicator of the composite score (RSI, Bollinger %B,
z-score, StochRSI, Williams %R) is computed on a synthetic RESIDUAL PRICE
INDEX instead of the real close. Everything you actually trade on stays on
the REAL price: entry/exit prices, ATR, stops, targets, trailing, volume
filter, position sizing, correlation filter.

HOW IT PLUGS IN (no edit to backtester.py):
  1. add_residual_columns(data, sectors) returns a COPY of `data` with 5
     extra columns per ticker: R_Open, R_High, R_Low, R_Close, R_valid.
     They are NaN exactly where the real Close is NaN, so the backtester's
     `data[t].dropna()` keeps exactly the same rows as before (verified at
     build time by _verify_rowsets).
  2. `with residual_scoring(backtester): run_backtest(data=data_aug, ...)`
     temporarily swaps backtester._compute_mr_score_at_date for a wrapper
     that (a) computes stops/ATR/price/volume from the real columns and
     (b) replaces ONLY `signal_score` with the score computed on the
     residual columns. The original function is restored on exit, even on
     error. Outside the `with` block nothing is different.

   This is a TEST-PHASE mechanism. If the residual mode is adopted, it
   becomes a proper opt-in parameter of run_backtest() and scorer_mr.

POINT-IN-TIME GUARANTEES:
  - Betas on day t are estimated on a window that ENDS `beta_gap` trading
    days before t (default 21): the recent drop we want to measure never
    contaminates its own beta.
  - The residual index at date d uses only returns and betas up to d.
  - Sector peer average is leave-one-out (the stock is not in its own
    benchmark) and needs >= min_sector_peers peers that day.

KNOWN CAVEATS (document, don't hide):
  - Sectors come from sector_lookup = TODAY's GICS, not point-in-time
    (e.g. GOOGL/META moved to Communication Services in 2018).
  - If SPY is not inside `data`, it is downloaded via yfinance
    (auto_adjust=True); tiny mismatch vs data_engine's adjustment possible.
  - Sector averages use every ticker in `data` that has a sector, i.e. the
    same survivorship caveats as the price data itself.

Run `python residual_reversal.py` for the synthetic self-test.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pandas as pd

RESID_COLS = ["R_Open", "R_High", "R_Low", "R_Close", "R_valid"]

# LOCKED defaults — decided BEFORE looking at any backtest result.
# Do not tune these against backtest output (curve-fitting guardrail).
DEFAULT_PARAMS = dict(
    beta_window       = 252,    # ~1 year of daily returns for beta estimation
    beta_min_periods  = 126,    # need at least ~6 months of overlap
    beta_gap          = 21,     # beta window ends ~1 month before the scored day
    shrink_weight     = 2 / 3,  # beta_used = 2/3 * estimate + 1/3 * 1.0 (Blume-style)
    min_sector_peers  = 3,      # fewer peers that day -> market-only model
    min_resid_history = 272,    # residual index must be this old (days) before it is scored
                                # (252 for the z-score window + margin, so no raw/residual mixing)
    return_clip       = 0.50,   # clip single-day returns at +-50% ONLY inside sector averages
)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Market series
# ─────────────────────────────────────────────────────────────────────────────
def _market_close(data: pd.DataFrame, market_ticker: str) -> tuple[pd.Series, str]:
    tickers = data.columns.get_level_values(0).unique()
    if market_ticker in tickers:
        return data[market_ticker]["Close"].astype(float), "data"

    import yfinance as yf
    start = (data.index.min() - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    end = (data.index.max() + pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    raw = yf.download(market_ticker, start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError(f"Could not get {market_ticker} prices (not in data, yfinance failed).")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw.index = pd.to_datetime(raw.index).tz_localize(None)
    return raw["Close"].astype(float).reindex(data.index), "yfinance"


# ─────────────────────────────────────────────────────────────────────────────
# 2. Residual returns (the core math)
# ─────────────────────────────────────────────────────────────────────────────
def compute_residual_returns(
    close: pd.DataFrame,          # dates x tickers, real closes
    market_close: pd.Series,      # dates, SPY close
    sectors: dict | None,         # {ticker: sector}; missing/"Unknown" -> market-only
    params: dict | None = None,
) -> dict:
    """
    Daily model, per stock i and day t:

        r_i,t = b_mkt * r_mkt,t + b_sec * (r_sec,t - r_mkt,t) + residual_i,t

    r_sec is the leave-one-out equal-weight average of the stock's sector
    peers. Using the sector EXCESS return (sector minus market) as the
    second factor keeps the two factors from being almost collinear.
    Betas: rolling OLS with intercept, lagged by beta_gap+1 days, shrunk
    toward 1.0, clipped to sane ranges. The intercept (alpha) is NOT
    subtracted: we remove only what the market and sector explain.
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    sectors = sectors or {}

    R = close.pct_change(fill_method=None)
    m = market_close.reindex(close.index).pct_change(fill_method=None)
    Rc = R.clip(-p["return_clip"], p["return_clip"])

    # ── sector excess return, leave-one-out ─────────────────────────────────
    x_sec = pd.DataFrame(np.nan, index=R.index, columns=R.columns)
    groups: dict[str, list] = {}
    for t in R.columns:
        s = sectors.get(t)
        if s and s != "Unknown":
            groups.setdefault(s, []).append(t)
    for _, members in groups.items():
        sub = Rc[members]
        notna = sub.notna().to_numpy()
        vals = sub.fillna(0.0).to_numpy()
        tot_sum = vals.sum(axis=1, keepdims=True)
        tot_n = notna.sum(axis=1, keepdims=True)
        loo_n = tot_n - notna
        loo_sum = tot_sum - vals
        with np.errstate(invalid="ignore", divide="ignore"):
            loo = np.where(loo_n >= p["min_sector_peers"], loo_sum / loo_n, np.nan)
        x_sec[members] = loo - m.to_numpy()[:, None]
    x2 = x_sec.fillna(0.0)   # no sector info that day -> factor is 0 (market-only)

    # ── rolling 2-factor OLS via rolling moments (all tickers at once) ──────
    m_mat = pd.DataFrame(np.repeat(m.to_numpy()[:, None], R.shape[1], axis=1),
                         index=R.index, columns=R.columns)
    valid = R.notna() & m_mat.notna()
    Y, X1, X2 = R.where(valid), m_mat.where(valid), x2.where(valid)

    def rmean(df):
        return df.rolling(p["beta_window"], min_periods=p["beta_min_periods"]).mean()

    mx1, mx2, my = rmean(X1), rmean(X2), rmean(Y)
    v1 = rmean(X1 * X1) - mx1 ** 2
    v2 = rmean(X2 * X2) - mx2 ** 2
    c12 = rmean(X1 * X2) - mx1 * mx2
    c1y = rmean(X1 * Y) - mx1 * my
    c2y = rmean(X2 * Y) - mx2 * my

    det = v1 * v2 - c12 ** 2
    sector_ok = (v2 > 1e-10) & (det > 1e-14)
    with np.errstate(invalid="ignore", divide="ignore"):
        b1_two = (v2 * c1y - c12 * c2y) / det
        b2_two = (v1 * c2y - c12 * c1y) / det
        b1_one = c1y / v1
    b_mkt = b1_two.where(sector_ok, b1_one)
    b_sec = b2_two.where(sector_ok, 0.0).where(b_mkt.notna())

    # lag: beta used on day t was estimated on a window ending t-(gap+1)
    lag = p["beta_gap"] + 1
    b_mkt, b_sec, sector_ok = b_mkt.shift(lag), b_sec.shift(lag), sector_ok.shift(lag, fill_value=False)

    w = p["shrink_weight"]
    b_mkt = (w * b_mkt + (1 - w) * 1.0).clip(0.0, 3.0)
    b_sec = (w * b_sec + (1 - w) * 1.0).where(sector_ok, 0.0).where(b_mkt.notna()).clip(-1.0, 3.0)

    resid = R - b_mkt * m_mat - b_sec * x2

    return dict(resid=resid, b_mkt=b_mkt, b_sec=b_sec, r_mkt=m, x_sec=x_sec, r=R)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Residual price index + augmented data
# ─────────────────────────────────────────────────────────────────────────────
def _residual_close(close: pd.DataFrame, resid: pd.DataFrame, b_mkt: pd.DataFrame,
                    min_hist: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Before betas exist: R_Close = real close, R_valid = 0.
    From the first day with betas: R_Close starts AT the real close and then
    compounds ONLY the residual returns. R_valid = 1 once the residual index
    is at least `min_hist` days old (so a 252-day z-score never mixes the
    raw pre-period with the residual one).
    """
    started = (b_mkt.notna() & close.notna()).astype(int).cummax().astype(bool)
    e = resid.where(started).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    growth = (1.0 + e).cumprod()

    first_idx = started.to_numpy().argmax(axis=0)          # row of first start
    has_start = started.to_numpy().any(axis=0)
    rows = np.arange(close.shape[1])
    anchor_close = close.to_numpy()[first_idx, rows]
    anchor_growth = growth.to_numpy()[first_idx, rows]
    scale = np.where(has_start, anchor_close / anchor_growth, np.nan)

    r_close = pd.DataFrame(growth.to_numpy() * scale[None, :], index=close.index, columns=close.columns)
    r_close = r_close.where(started, close).where(close.notna())

    age = started.cumsum()
    r_valid = ((age >= min_hist) & b_mkt.notna()).astype(float).where(close.notna())
    return r_close, r_valid


def add_residual_columns(
    data: pd.DataFrame,
    sectors: dict | None,
    market_ticker: str = "SPY",
    params: dict | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    Returns (data_aug, info). data_aug = copy of `data` + R_* columns per
    ticker. info holds the betas / factor returns for the explain_* helpers.
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    tickers = list(data.columns.get_level_values(0).unique())
    close = pd.DataFrame({t: data[t]["Close"].astype(float) for t in tickers})
    mkt, src = _market_close(data, market_ticker)

    stock_cols = [t for t in tickers if t != market_ticker]
    res = compute_residual_returns(close[stock_cols], mkt, sectors, p)
    r_close, r_valid = _residual_close(close[stock_cols], res["resid"], res["b_mkt"], p["min_resid_history"])

    frames = {}
    for t in tickers:
        df = data[t].copy()
        c = df["Close"].astype(float)
        if t in r_close.columns:
            rc = r_close[t]
            ratio = rc / c                         # residual level / real level, same day
            df["R_Open"] = df["Open"] * ratio      # keep the day's shape (gap, range),
            df["R_High"] = df["High"] * ratio      # shift only its level
            df["R_Low"] = df["Low"] * ratio
            df["R_Close"] = rc
            df["R_valid"] = r_valid[t]
        else:                                      # market ticker: never scored in residual mode
            df["R_Open"], df["R_High"], df["R_Low"], df["R_Close"] = df["Open"], df["High"], df["Low"], c
            df["R_valid"] = pd.Series(0.0, index=df.index).where(c.notna())
        frames[t] = df
    data_aug = pd.concat(frames, axis=1)

    _verify_rowsets(data, data_aug, tickers)

    info = dict(params=p, market_source=src, market_ticker=market_ticker, **res)
    if verbose:
        last = res["b_mkt"].ffill().iloc[-1]
        n_valid = int((r_valid.iloc[-1] == 1).sum())
        print(f"Residual columns built: {len(stock_cols)} tickers | market from {src} | "
              f"valid on last date: {n_valid}")
        print(f"  beta_mkt (last date) median {last.median():.2f}, "
              f"p10 {last.quantile(.1):.2f}, p90 {last.quantile(.9):.2f}")
        print(f"  rowset check: OK (dropna() keeps identical rows for every ticker)")
    return data_aug, info


def _verify_rowsets(data: pd.DataFrame, data_aug: pd.DataFrame, tickers: list) -> None:
    bad = []
    for t in tickers:
        a = data[t].dropna().index
        b = data_aug[t].dropna().index
        if not a.equals(b):
            bad.append(t)
    if bad:
        raise AssertionError(f"R_* columns changed dropna() rows for {len(bad)} tickers, e.g. {bad[:5]}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Scoring swap (context manager)
# ─────────────────────────────────────────────────────────────────────────────
_PATCH_FLAG = "_residual_patch_active"


def _make_residual_scorer(original):
    def residual_scorer(df, date, stop_atr_mult=1.5, target_atr_mult=4.0,
                        atr_trail_mult=2.5, weights=None):
        if "R_Close" not in df.columns:
            raise RuntimeError("Residual mode needs data_aug from add_residual_columns(), "
                               "but the ticker frame has no R_* columns.")
        valid_upto = df["R_valid"][df.index <= date]
        if valid_upto.empty or valid_upto.iloc[-1] < 1:
            return None

        w = dict(weights or {})
        raw_cols = [c for c in df.columns if not c.startswith("R_")]

        # (a) REAL price side: price, ATR, stops, target, avg volume.
        #     rsi_max disabled here: the RSI filter is applied on the residual side.
        raw = original(df[raw_cols], date, stop_atr_mult=stop_atr_mult,
                       target_atr_mult=target_atr_mult, atr_trail_mult=atr_trail_mult,
                       weights={**w, "rsi_max": np.inf})
        if raw is None:
            return None

        # (b) RESIDUAL side: same scoring formula, fed with the residual OHLC
        #     (Volume stays real). Includes the rsi_max filter.
        rdf = df[["R_Open", "R_High", "R_Low", "R_Close", "Volume"]].rename(
            columns={"R_Open": "Open", "R_High": "High", "R_Low": "Low", "R_Close": "Close"})
        res = original(rdf, date, stop_atr_mult=stop_atr_mult,
                       target_atr_mult=target_atr_mult, atr_trail_mult=atr_trail_mult,
                       weights=w)
        if res is None:
            return None

        out = dict(raw)
        out["signal_score"] = res["signal_score"]
        return out

    return residual_scorer


@contextmanager
def residual_scoring(backtester_module):
    """
    with residual_scoring(backtester):
        res = backtester.run_backtest(data=data_aug, ...)
    """
    if getattr(backtester_module, _PATCH_FLAG, False):
        raise RuntimeError("residual_scoring is already active (nested use).")
    original = backtester_module._compute_mr_score_at_date
    backtester_module._compute_mr_score_at_date = _make_residual_scorer(original)
    setattr(backtester_module, _PATCH_FLAG, True)
    try:
        yield
    finally:
        backtester_module._compute_mr_score_at_date = original
        setattr(backtester_module, _PATCH_FLAG, False)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Explain / inspect helpers (for understanding, not for the decision)
# ─────────────────────────────────────────────────────────────────────────────
def explain_ticker(backtester_module, data_aug, info, ticker, date, weights=None, lookback=20):
    """
    One stock, one date: how much of the last `lookback` days' move was
    market, sector, and the stock itself; plus raw vs residual score.
    """
    date = pd.Timestamp(date)
    idx = data_aug.index[data_aug.index <= date]
    if len(idx) < lookback + 1:
        print("not enough data"); return None
    d0, d1 = idx[-lookback - 1], idx[-1]
    win = (info["r"].index > d0) & (info["r"].index <= d1)

    r = info["r"][ticker][win]
    m = info["r_mkt"][win]
    xs = info["x_sec"][ticker][win].fillna(0.0)
    e = info["resid"][ticker][win]
    bm, bs = info["b_mkt"][ticker].loc[d1], info["b_sec"][ticker].loc[d1]

    def cum(s):
        return (np.prod(1 + s.fillna(0.0)) - 1) * 100

    stock, mkt, sec_ex = cum(r), cum(m), cum(xs)
    resid = cum(e)
    explained = stock - resid

    orig = backtester_module._compute_mr_score_at_date
    if getattr(backtester_module, _PATCH_FLAG, False):
        raise RuntimeError("call explain_ticker outside the residual_scoring block")
    tdf = data_aug[ticker].dropna()
    raw_cols = [c for c in tdf.columns if not c.startswith("R_")]
    raw_score = orig(tdf[raw_cols], d1, weights={**(weights or {}), "rsi_max": np.inf})
    with residual_scoring(backtester_module):
        res_score = backtester_module._compute_mr_score_at_date(tdf, d1, weights=weights)

    print(f"{ticker}  {d0.date()} -> {d1.date()}  ({lookback} trading days)")
    print(f"  stock move            {stock:+7.2f}%")
    print(f"  market (SPY) move     {mkt:+7.2f}%   beta_mkt used {bm:.2f}")
    print(f"  sector excess move    {sec_ex:+7.2f}%   beta_sec used {bs:.2f}")
    print(f"  explained by mkt+sec  {explained:+7.2f}%")
    print(f"  RESIDUAL (own) move   {resid:+7.2f}%")
    print(f"  score raw      {raw_score['signal_score'] if raw_score else 'n/a'}")
    print(f"  score residual {res_score['signal_score'] if res_score else 'n/a (filtered/invalid)'}")
    return dict(stock=stock, market=mkt, sector_excess=sec_ex, residual=resid,
                b_mkt=bm, b_sec=bs,
                raw_score=raw_score["signal_score"] if raw_score else None,
                resid_score=res_score["signal_score"] if res_score else None)


def compare_candidates(backtester_module, data_aug, date, weights=None, universe=None, top=10):
    """Top-`top` tickers by raw score vs by residual score on one date."""
    date = pd.Timestamp(date)
    orig = backtester_module._compute_mr_score_at_date
    tickers = universe or list(data_aug.columns.get_level_values(0).unique())
    raw_rows, res_rows = [], []
    scorer = _make_residual_scorer(orig)
    for t in tickers:
        tdf = data_aug[t].dropna()
        if tdf.empty or tdf.index[0] > date:
            continue
        raw_cols = [c for c in tdf.columns if not c.startswith("R_")]
        try:
            a = orig(tdf[raw_cols], date, weights=weights)
            b = scorer(tdf, date, weights=weights)
        except Exception:
            continue
        if a:
            raw_rows.append((t, a["signal_score"]))
        if b:
            res_rows.append((t, b["signal_score"]))
    raw_top = sorted(raw_rows, key=lambda x: -x[1])[:top]
    res_top = sorted(res_rows, key=lambda x: -x[1])[:top]
    n = max(len(raw_top), len(res_top))
    out = pd.DataFrame({
        "raw_ticker": [x[0] for x in raw_top] + [None] * (n - len(raw_top)),
        "raw_score": [x[1] for x in raw_top] + [None] * (n - len(raw_top)),
        "resid_ticker": [x[0] for x in res_top] + [None] * (n - len(res_top)),
        "resid_score": [x[1] for x in res_top] + [None] * (n - len(res_top)),
    })
    common = set(out["raw_ticker"]) & set(out["resid_ticker"]) - {None}
    print(f"{date.date()}: {len(common)}/{top} tickers common to both top-{top} lists")
    return out


def compare_runs(res_base: dict, res_resid: dict) -> pd.DataFrame:
    keys = ["annual_return", "total_return", "sharpe_ratio", "sortino_ratio", "calmar_ratio",
            "max_drawdown", "n_trades", "win_rate", "profit_factor", "outperformance"]
    sb, sr = res_base["summary"], res_resid["summary"]
    tab = pd.DataFrame({"baseline": [sb.get(k) for k in keys],
                        "residual": [sr.get(k) for k in keys]}, index=keys)

    tb, tr = res_base["trades"], res_resid["trades"]
    if len(tb) and len(tr):
        kb = set(zip(tb["ticker"], pd.to_datetime(tb["entry_date"]).dt.to_period("M")))
        kr = set(zip(tr["ticker"], pd.to_datetime(tr["entry_date"]).dt.to_period("M")))
        print(f"Trade overlap (same ticker, same entry month): {len(kb & kr)} "
              f"= {len(kb & kr) / max(len(kr), 1):.0%} of residual trades")
    return tab


def verdict(res_base: dict, res_resid: dict, min_sharpe_gain: float, max_dd_worse_pp: float) -> bool:
    sb, sr = res_base["summary"], res_resid["summary"]
    d_sharpe = sr["sharpe_ratio"] - sb["sharpe_ratio"]
    d_dd = sr["max_drawdown"] - sb["max_drawdown"]      # negative = deeper drawdown
    ok_sharpe = d_sharpe >= min_sharpe_gain
    ok_dd = d_dd >= -max_dd_worse_pp
    print(f"Sharpe change {d_sharpe:+.2f} (need >= +{min_sharpe_gain:.2f}) -> {'PASS' if ok_sharpe else 'FAIL'}")
    print(f"MaxDD change  {d_dd:+.2f}pp (may worsen by at most {max_dd_worse_pp:.1f}pp) -> {'PASS' if ok_dd else 'FAIL'}")
    passed = ok_sharpe and ok_dd
    print("VERDICT:", "candidate PASSES pre-registered criteria" if passed
          else "does NOT pass -> baseline stays; do not tune and retry")
    return passed


# ─────────────────────────────────────────────────────────────────────────────
# 6. Synthetic self-test
# ─────────────────────────────────────────────────────────────────────────────
def _self_test(seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=1500)
    n_sec, per_sec = 3, 20
    mkt_r = rng.normal(0.0004, 0.011, len(idx))
    sec_r = rng.normal(0.0, 0.007, (len(idx), n_sec))    # sector-specific shocks

    closes, sectors, true_b, true_e = {}, {}, {}, {}
    for s in range(n_sec):
        for j in range(per_sec):
            t = f"S{s}_{j}"
            bm = rng.uniform(0.5, 1.8)
            e = rng.normal(0, 0.012, len(idx))
            r = bm * mkt_r + sec_r[:, s] + e
            closes[t] = 50 * np.cumprod(1 + r)
            sectors[t], true_b[t], true_e[t] = f"Sec{s}", bm, e
    cols = {}
    for t, c in closes.items():
        for f, x in [("Open", c), ("High", c * 1.01), ("Low", c * 0.99), ("Close", c),
                     ("Volume", np.full(len(idx), 1e6))]:
            cols[(t, f)] = x
    spy = 100 * np.cumprod(1 + mkt_r)
    for f, x in [("Open", spy), ("High", spy), ("Low", spy), ("Close", spy), ("Volume", np.full(len(idx), 1e8))]:
        cols[("SPY", f)] = x
    data = pd.DataFrame(cols, index=idx)
    data.columns = pd.MultiIndex.from_tuples(data.columns)
    data.loc[idx[700:720], ("S0_0", "Close")] = np.nan      # a data gap

    data_aug, info = add_residual_columns(data, sectors, verbose=False)

    # (1) sector factor works: residuals of same-sector stocks should be
    #     almost uncorrelated (the shared sector shock is removed)
    same = []
    for s_ in range(n_sec):
        cols_ = [f"S{s_}_{j}" for j in range(per_sec)]
        cm = info["resid"][cols_].iloc[400:].corr().to_numpy()
        same.append(np.nanmean(cm[np.triu_indices(per_sec, 1)]))
    raw_same = []
    for s_ in range(n_sec):
        cols_ = [f"S{s_}_{j}" for j in range(per_sec)]
        cm = info["r"][cols_].iloc[400:].corr().to_numpy()
        raw_same.append(np.nanmean(cm[np.triu_indices(per_sec, 1)]))
    # (2) residual returns vs true idiosyncratic noise (after warmup)
    cors = []
    for t in closes:
        s = pd.Series(true_e[t], index=idx)
        rr = info["resid"][t]
        ok = rr.notna() & (rr.index > idx[400])
        cors.append(np.corrcoef(rr[ok], s[ok])[0, 1])
    # (3) market move does not leak into residuals
    leak = np.mean([abs(np.corrcoef(info["resid"][t].iloc[400:].fillna(0), mkt_r[400:])[0, 1])
                    for t in closes])
    print(f"self-test: same-sector corr raw {np.mean(raw_same):.2f} -> residual {np.mean(same):.2f} | "
          f"corr(residual, true noise) median {np.median(cors):.3f} | "
          f"mean |corr(residual, market)| {leak:.3f}")
    # leave-one-out benchmarks create a small mechanical negative correlation
    # of about -1/(peers-1) between peers' residuals; real GICS sectors have
    # 20-80 members, so this is ~ -0.01 to -0.05 in practice.
    assert abs(np.mean(same) + 1 / (per_sec - 1)) < 0.08, "sector shock not removed"
    assert np.median(cors) > 0.90, "residuals do not recover the idiosyncratic noise"
    # some leak is expected: betas are shrunk toward 1 on purpose (stability > precision)
    assert leak < 0.15, "market move leaks into residuals"
    print("self-test PASSED")


if __name__ == "__main__":
    _self_test()
