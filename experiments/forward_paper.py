"""
Phase 2b: three paper portfolios (no money) on new data, run by the close run of
mega_cap_alert.py. Observation only: nothing here touches score, filters or order.
Τρία εικονικά χαρτοφυλάκια σε νέα δεδομένα. Μόνο παρατήρηση.

One trading day D is processed only once its close is known, in this order:
  1. orders decided on the previous day are filled at D's Open
  2. open positions (entered before D) go through backtester._check_exit_daily
  3. if D is the first trading day of its month: re-score the positions (close
     those below the exit threshold at D's close) and decide the new orders,
     which fill at the NEXT day's Open
Every decision uses bars up to and including D only.

State lives in logs/forward/<variant>/ (state.json, trades.csv, equity.csv) and
is committed back by the workflow. A day already processed is never processed
again, so a second run on the same day changes nothing.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

import backtester
from config_locked import assert_single_change, baseline_kwargs
from experiments.shadow.scan_log import config_hash, market_closed

FORWARD_DIR = Path("logs") / "forward"
BENCHMARK = "SPY"
VARIANTS = {
    "fwd_baseline": {},
    "fwd_B20": {"exit_variant": "B_time_exit", "time_exit_days": 20},
    "fwd_B40": {"exit_variant": "B_time_exit", "time_exit_days": 40},
}
LABELS = {"fwd_baseline": "baseline", "fwd_B20": "B20", "fwd_B40": "B40"}
# trading days without a price before a held ticker is closed at its last close
DELISTED_AFTER = 10
_LEVELS = ("entry_price", "peak_price", "atr_at_entry", "target_2", "last_close")


def variant_config(name: str) -> dict:
    """The locked baseline with only the variant's exit settings changed."""
    kw = baseline_kwargs(None, None)
    kw.update(VARIANTS[name])
    assert_single_change(kw, allowed={"exit_variant", "time_exit_days"})
    kw.setdefault("exit_variant", "baseline")
    kw.setdefault("time_exit_days", 40)
    return kw


def _new_state(day: str, capital: float) -> dict:
    return {"forward_start": day, "last_processed": None, "capital": capital,
            "positions": {}, "pending": []}


def _bars(data: pd.DataFrame, ticker: str) -> pd.DataFrame | None:
    if ticker not in data.columns.get_level_values(0):
        return None
    df = data[ticker].dropna(subset=["Open", "High", "Low", "Close"])
    return df if len(df) else None


def _rebase(pos: dict, df: pd.DataFrame) -> None:
    """
    Prices are dividend/split adjusted, so history moves between runs. Bring the
    stored levels onto today's scale, using the close we saw last time.
    """
    ref = pd.Timestamp(pos["last_date"])
    if ref not in df.index:
        return
    factor = float(df.at[ref, "Close"]) / pos["last_close"]
    if abs(factor - 1) < 1e-6:
        return
    for key in _LEVELS:
        pos[key] *= factor
    pos["shares"] /= factor


def _close(state: dict, ticker: str, day: str, raw_price: float, reason: str,
           cfg: dict, trades: list) -> None:
    pos = state["positions"].pop(ticker)
    price = float(raw_price) * (1 - cfg["slippage_pct"])
    fee = backtester._ib_commission(pos["shares"], price, cfg["commission_per_share"],
                                    cfg["commission_min"], cfg["commission_max_pct"])
    state["capital"] += pos["shares"] * price - fee
    trades.append({
        "ticker": ticker, "entry_date": pos["entry_date"], "exit_date": day,
        "entry_price": round(pos["entry_price"], 4), "exit_price": round(price, 4),
        "shares": round(pos["shares"], 6),
        "pnl_pct": round((price / pos["entry_price"] - 1) * 100, 2),
        "exit_reason": reason, "signal_score": pos["signal_score"],
    })


def _fill_orders(state: dict, data: pd.DataFrame, day: pd.Timestamp, cfg: dict) -> None:
    orders, state["pending"] = state["pending"], []
    for order in orders:
        ticker = order["ticker"]
        df = _bars(data, ticker)
        if ticker in state["positions"] or df is None or day not in df.index:
            continue
        raw = float(df.at[day, "Open"])
        if raw <= 0:
            continue
        price = raw * (1 + cfg["slippage_pct"])
        shares = order["allocated"] / price
        state["capital"] -= shares * price + backtester._ib_commission(
            shares, price, cfg["commission_per_share"], cfg["commission_min"],
            cfg["commission_max_pct"])
        # ATR is from the signal day; put it on the fill day's price scale
        signal = pd.Timestamp(order["signal_date"])
        scale = float(df.at[signal, "Close"]) / order["signal_close"] if signal in df.index else 1.0
        atr = order["atr"] * scale
        state["positions"][ticker] = {
            "shares": shares, "entry_price": price, "entry_date": day.strftime("%Y-%m-%d"),
            "peak_price": price, "atr_at_entry": atr,
            "target_2": round(price + cfg["target_atr_mult"] * atr, 2),
            "signal_score": order["score"],
            "last_date": day.strftime("%Y-%m-%d"), "last_close": float(df.at[day, "Close"]),
        }


def _check_exits(state: dict, data: pd.DataFrame, days: pd.DatetimeIndex, day: pd.Timestamp,
                 cfg: dict, trades: list) -> None:
    label = day.strftime("%Y-%m-%d")
    for ticker in list(state["positions"]):
        pos = state["positions"][ticker]
        df = _bars(data, ticker)
        if df is not None:
            _rebase(pos, df)
        if df is None or day not in df.index:
            missing = int(((days > pd.Timestamp(pos["last_date"])) & (days <= day)).sum())
            if missing >= DELISTED_AFTER:
                _close(state, ticker, label, pos["last_close"], "delisted", cfg, trades)
            continue
        if pd.Timestamp(pos["entry_date"]) < day:          # entry day is not checked (as in the backtest)
            live = dict(pos, entry_date=pd.Timestamp(pos["entry_date"]), guard_days=cfg["guard_days"],
                        hard_floor_atr=cfg["hard_floor_atr"],
                        trail_trigger_atr=cfg["trail_trigger_atr"])
            reason, price, _ = backtester._check_exit_daily(
                live, df.loc[[day]], max_hold_days=cfg["max_hold_days"],
                atr_trail_mult=cfg["atr_trail_mult"],
                realistic_stop_fills=cfg["realistic_stop_fills"],
                exit_variant=cfg["exit_variant"], time_exit_days=cfg["time_exit_days"],
                full_index=df.index)
            pos["peak_price"] = float(live["peak_price"])
            if reason:
                _close(state, ticker, label, price, reason, cfg, trades)
                continue
        pos["last_date"], pos["last_close"] = label, float(df.at[day, "Close"])


def _score(df: pd.DataFrame, day: pd.Timestamp, cfg: dict, cache: dict, ticker: str) -> dict | None:
    """The backtester's point-in-time score (same for all variants, so cached)."""
    key = (ticker, day)
    if key not in cache:
        try:
            cache[key] = backtester._compute_mr_score_at_date(
                df, day, target_atr_mult=cfg["target_atr_mult"],
                atr_trail_mult=cfg["atr_trail_mult"], weights=cfg["scorer_weights"])
        except Exception:                        # one bad ticker must not stop the log
            cache[key] = None
    return cache[key]


def _review(state: dict, data: pd.DataFrame, universe: list[str], day: pd.Timestamp,
            cfg: dict, trades: list, cache: dict) -> None:
    label = day.strftime("%Y-%m-%d")
    for ticker in list(state["positions"]):
        df = _bars(data, ticker)
        if df is None or day not in df.index:
            continue
        result = _score(df, day, cfg, cache, ticker)
        if result is None:
            continue
        if result["signal_score"] >= cfg["exit_score_threshold"]:
            if result["atr"] > 0:
                state["positions"][ticker]["atr_at_entry"] = float(result["atr"])
            continue
        _close(state, ticker, label, df.at[day, "Close"], "score_deterioration", cfg, trades)

    slots = cfg["top_n"] - len(state["positions"])
    if slots <= 0 or state["capital"] <= 100:
        return
    scored = []
    for ticker in sorted(set(universe)):
        df = _bars(data, ticker)
        if ticker == BENCHMARK or ticker in state["positions"] or df is None or day not in df.index:
            continue
        result = _score(df, day, cfg, cache, ticker)
        if result and result["signal_score"] >= cfg["signal_threshold"]:
            scored.append((ticker, result, float(df.at[day, "Close"])))
    scored.sort(key=lambda x: x[1]["signal_score"], reverse=True)      # ties stay alphabetical
    allocated = state["capital"] / cfg["top_n"]
    state["pending"] = [
        {"ticker": t, "score": float(r["signal_score"]), "atr": float(r["atr"]),
         "signal_date": label, "signal_close": close, "allocated": allocated}
        for t, r, close in scored[:slots]
    ]


def step(state: dict, data: pd.DataFrame, universe: list[str], days: pd.DatetimeIndex,
         day: pd.Timestamp, cfg: dict, cache: dict) -> tuple[list[dict], dict]:
    """Process one day in place. Returns (closed trades, equity row)."""
    trades: list[dict] = []
    _fill_orders(state, data, day, cfg)
    _check_exits(state, data, days, day, cfg, trades)
    before = days[days < day]
    if len(before) and (before[-1].year, before[-1].month) != (day.year, day.month):
        _review(state, data, universe, day, cfg, trades, cache)
    state["last_processed"] = day.strftime("%Y-%m-%d")
    value = state["capital"] + sum(p["shares"] * p["last_close"] for p in state["positions"].values())
    row = {"date": state["last_processed"], "value": round(value, 2),
           "cash": round(state["capital"], 2), "n_positions": len(state["positions"])}
    return trades, row


def held_tickers(folder: Path = FORWARD_DIR) -> set[str]:
    """Tickers that need prices even if they are no longer in the universe."""
    out: set[str] = set()
    for name in VARIANTS:
        path = Path(folder) / name / "state.json"
        if path.exists():
            state = json.loads(path.read_text(encoding="utf-8"))
            out |= set(state["positions"]) | {o["ticker"] for o in state["pending"]}
    return out


def _append(path: Path, rows: list[dict], date_column: str, done: str | None) -> None:
    """Add rows; anything newer than the saved state (a crashed run) is replaced."""
    if not rows:
        return
    table = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        old = old[old[date_column] <= done] if done else old.iloc[0:0]
        table = pd.concat([old, table], ignore_index=True)
    table.to_csv(path, index=False)


def update(data: pd.DataFrame, universe: list[str], prices_at: datetime,
           folder: Path = FORWARD_DIR, write: bool = True) -> dict:
    """
    Bring the three portfolios up to the last CLOSED bar of `data`, which must
    hold the universe, the held tickers and SPY (the trading calendar).
    Returns {variant: state}. write=False computes without touching the files.
    """
    calendar = _bars(data, BENCHMARK)
    if calendar is None:
        raise ValueError(f"{BENCHMARK} prices missing")
    days = calendar.index
    if not market_closed(days[-1].strftime("%Y-%m-%d"), prices_at):
        days = days[:-1]                              # today's bar is not final yet

    cache: dict = {}
    out = {}
    h = config_hash()                                 # locked scorer + library version
    for name in VARIANTS:
        cfg = variant_config(name)
        path = Path(folder) / name
        state_file = path / "state.json"
        if state_file.exists():
            state = json.loads(state_file.read_text(encoding="utf-8"))
        else:
            state = _new_state(days[-1].strftime("%Y-%m-%d"), float(cfg["initial_capital"]))
        done = state["last_processed"]
        todo = days[days > pd.Timestamp(done)] if done else days[days >= pd.Timestamp(state["forward_start"])]
        if len(todo) == 0:
            out[name] = state
            continue

        state = copy.deepcopy(state)
        trades, equity = [], []
        start = pd.Timestamp(state["forward_start"])
        for day in todo:
            closed, row = step(state, data, universe, days, day, cfg, cache)
            base = calendar["Close"].get(start)
            row["spy_value"] = (round(cfg["initial_capital"] * calendar.at[day, "Close"] / base, 2)
                                if base else None)
            row["config_hash"] = h
            trades += [dict(t, config_hash=h) for t in closed]
            equity.append(row)

        if write:
            path.mkdir(parents=True, exist_ok=True)
            _append(path / "trades.csv", trades, "exit_date", done)
            _append(path / "equity.csv", equity, "date", done)
            state_file.write_text(json.dumps(state, indent=1), encoding="utf-8")
        out[name] = state
    return out


def mail_line(folder: Path = FORWARD_DIR) -> str:
    """One line for the Shadow section: equity of the three portfolios and SPY."""
    parts, last, start, spy = [], None, None, None
    for name in VARIANTS:
        path = Path(folder) / name
        if not (path / "equity.csv").exists():
            return "Forward paper: δεν έχει ξεκινήσει ακόμα."
        row = pd.read_csv(path / "equity.csv").iloc[-1]
        start = json.loads((path / "state.json").read_text(encoding="utf-8"))["forward_start"]
        last, spy = row["date"], row["spy_value"]
        parts.append(f"{LABELS[name]} {row['value']:,.0f} ({int(row['n_positions'])} θέσεις)")
    if pd.notna(spy):
        parts.append(f"SPY {spy:,.0f}")
    return f"Forward paper από {start} έως {last}: " + " · ".join(parts)
