"""
Point-in-time join. Μόνο πληροφορία διαθέσιμη ΠΡΙΝ την απόφαση.

Every feature row carries `available_at` (when it became public). A decision
can only see rows with available_at STRICTLY earlier than its timestamp.
"""

from __future__ import annotations

import pandas as pd


def asof_join(
    features: pd.DataFrame,
    decisions: pd.DataFrame,
    by: str = "ticker",
    decision_col: str = "decision_timestamp",
) -> pd.DataFrame:
    """
    For each row of `decisions`, attach the latest row of `features` (same `by`)
    with available_at < decision timestamp. Rows with nothing available get NaN.
    Returns the decisions in their original order and index.
    """
    if "available_at" not in features.columns:
        raise ValueError("features must have an 'available_at' column")
    for col in (by, decision_col):
        if col not in decisions.columns:
            raise ValueError(f"decisions must have a '{col}' column")
    if by not in features.columns:
        raise ValueError(f"features must have a '{by}' column")
    if features["available_at"].isna().any():
        raise ValueError("features.available_at has missing values")
    if decisions[decision_col].isna().any():
        raise ValueError(f"decisions.{decision_col} has missing values")
    clash = (set(features.columns) & set(decisions.columns)) - {by}
    if clash:
        raise ValueError(f"column names present in both frames: {sorted(clash)}")

    left = decisions.copy()
    left["_order"] = range(len(left))
    left["_key"] = pd.to_datetime(left[decision_col]).astype("datetime64[ns]")
    right = features.copy()
    right["_key"] = pd.to_datetime(right["available_at"]).astype("datetime64[ns]")

    out = pd.merge_asof(
        left.sort_values("_key", kind="stable"),
        right.sort_values("_key", kind="stable"),
        on="_key", by=by,
        direction="backward",
        allow_exact_matches=False,     # strictly before
    ).sort_values("_order")
    out.index = decisions.index
    return out.drop(columns=["_order", "_key"])
