"""
Phase 5a: tags_v1 on the local news archive (read-only) and the tag counts of the
7 days before every pick in logs/claude_log.jsonl. No return analysis (5b).

    python -m experiments.news_archive_tags

The counts go to a SEPARATE file, logs/pick_news_tags.jsonl: claude_log.jsonl is
appended to by the workflow, and rewriting it here would cause merge conflicts.
"""

from __future__ import annotations

import json
import logging

import pandas as pd

from experiments.common import OUTPUT_DIR, ROOT
from experiments.shadow import news_tags

log = logging.getLogger("news_archive_tags")
ARCHIVE = ROOT / "data_local" / "news"
PICKS = ROOT / "logs" / "claude_log.jsonl"
PICK_TAGS = ROOT / "logs" / "pick_news_tags.jsonl"
OUT = OUTPUT_DIR / "news_tags.parquet"
DAYS = 7


def load_news(archive=ARCHIVE) -> pd.DataFrame:
    """One row per (ticker, article); the same article appears in many snapshots."""
    files = sorted(archive.glob("news_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no news_*.parquet in {archive}")
    news = pd.concat([pd.read_parquet(f, columns=["ticker", "finnhub_id", "headline",
                                                  "published_at"]) for f in files],
                     ignore_index=True)
    return news.drop_duplicates(["ticker", "finnhub_id"]).reset_index(drop=True)


def window_counts(news: pd.DataFrame, ticker: str, pick_date: str) -> dict:
    """Headlines published in [pick_date - 7 days, pick_date): the pick day is excluded."""
    end = pd.Timestamp(pick_date)
    rows = news[(news["ticker"] == ticker) & (news["published_at"] >= end - pd.Timedelta(days=DAYS))
                & (news["published_at"] < end)]
    return {"news_n": int(len(rows)), **news_tags.tag_counts(rows["headline"])}


def main() -> dict:
    news = load_news()
    tags = [news_tags.tag_headline(h) for h in news["headline"]]
    news["tags"] = [";".join(t) for t in tags]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    news.to_parquet(OUT, index=False)

    last = news["published_at"].max()
    records = []
    for line in PICKS.read_text(encoding="utf-8").splitlines():
        pick = json.loads(line)
        records.append({
            "date": pick["date"], "time": pick.get("time"), "ticker": pick["ticker"],
            "tags_version": news_tags.VERSION,
            # False: the local archive ends before the window does
            "window_complete": bool(pd.Timestamp(pick["date"]) <= last.normalize()),
            **window_counts(news, pick["ticker"], pick["date"]),
        })
    PICK_TAGS.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")

    days = news["published_at"].dt.normalize()
    return {
        "articles": int(len(news)), "tickers": int(news["ticker"].nunique()),
        "first": str(days.min().date()), "last": str(days.max().date()),
        "share_per_tag": {t: round(sum(t in x for x in tags) / len(tags), 3) for t in news_tags.TAGS},
        "picks": len(records),
        "picks_window_complete": sum(r["window_complete"] for r in records),
        "picks_without_news": sum(r["news_n"] == 0 for r in records),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(json.dumps(main(), indent=1))
