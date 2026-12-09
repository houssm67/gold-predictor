"""Live gold headlines for the dashboard: Google News RSS + FinBERT tags.

Headlines are for information only. They are not inputs to the 15-minute
signal (see REPORT.md section 10). Fetched every few minutes; FinBERT is
loaded once in the background and skipped if torch/transformers are missing.
"""
from __future__ import annotations

import logging
import threading
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import requests

from . import config

log = logging.getLogger("news")
RSS_URL = "https://news.google.com/rss/search"
RSS_QUERY = '("gold price" OR "gold prices" OR "gold futures" OR "spot gold") when:1d'
MAX_ITEMS = 30
MIN_INTERVAL_S = 120        # never hit the feed more than once per 2 minutes
MAX_BACKOFF_S = 30 * 60     # after errors, wait up to 30 minutes
HEADERS = {"User-Agent": "gold-direction-research/1.0"}


def parse_rss(xml_text: str) -> list[dict]:
    """Parse a Google News RSS document into headline dicts (newest first)."""
    root = ET.fromstring(xml_text)
    items = []
    for it in root.iter("item"):
        title = (it.findtext("title") or "").strip()
        source = (it.findtext("source") or "").strip()
        if source and title.endswith(" - " + source):
            title = title[: -len(source) - 3]
        link = (it.findtext("link") or "").strip()
        if not link.startswith(("https://", "http://")):
            link = ""
        try:
            published = parsedate_to_datetime(it.findtext("pubDate") or "").astimezone(timezone.utc)
        except (TypeError, ValueError):
            continue
        items.append({"title": title, "source": source, "link": link, "published": published.isoformat()})
    items.sort(key=lambda d: d["published"], reverse=True)
    seen, out = set(), []
    for d in items:  # the same story is often syndicated under one title
        key = d["title"].lower()
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out[:MAX_ITEMS]


class NewsFeed:
    """Keeps the latest headlines and their FinBERT sentiment. Thread-safe."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.items: list[dict] = []
        self.updated: datetime | None = None
        self.error: str | None = None
        self._scores: dict[str, dict] = {}
        self._model = None
        self._model_state = "loading"  # loading | ready | unavailable
        self._last_try = 0.0
        self._backoff = 0.0
        threading.Thread(target=self._load_model, daemon=True).start()

    def _load_model(self) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(config.FINBERT_MODEL)
            model = AutoModelForSequenceClassification.from_pretrained(config.FINBERT_MODEL).eval()
            self._model = (tok, model, torch)
            self._model_state = "ready"
            log.info("FinBERT loaded")
            self._score_missing()
        except Exception as exc:  # torch missing, blocked DLL, no network...
            self._model_state = "unavailable"
            log.warning("FinBERT unavailable, headlines shown without sentiment: %s", exc)

    def _score_missing(self) -> None:
        if self._model is None:
            return
        with self.lock:
            todo = [d["title"] for d in self.items if d["title"] not in self._scores]
        if not todo:
            return
        tok, model, torch = self._model
        with torch.no_grad():
            enc = tok(todo, padding=True, truncation=True, max_length=64, return_tensors="pt")
            probs = torch.softmax(model(**enc).logits, dim=-1).numpy()
        labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
        with self.lock:
            for title, p in zip(todo, probs):
                d = dict(zip(labels, map(float, p)))
                score = d["positive"] - d["negative"]
                label = "positive" if score > 0.25 else "negative" if score < -0.25 else "neutral"
                self._scores[title] = {"score": score, "label": label}

    def refresh(self) -> None:
        """Fetch the RSS feed and score any new headlines.

        Rate-limited: at most once per MIN_INTERVAL_S, and after a failure it
        backs off (2, 4, 8 ... up to 30 minutes), keeping the last headlines.
        """
        import time
        now = time.monotonic()
        if now - self._last_try < max(MIN_INTERVAL_S, self._backoff):
            return
        self._last_try = now
        try:
            r = requests.get(RSS_URL, params={"q": RSS_QUERY, "hl": "en-US", "gl": "US", "ceid": "US:en"},
                             headers=HEADERS, timeout=20)
            r.raise_for_status()
            items = parse_rss(r.text)
        except Exception as exc:
            self._backoff = min(MAX_BACKOFF_S, max(240.0, self._backoff * 2))
            code = getattr(getattr(exc, "response", None), "status_code", None)
            reason = "rate-limited by the news source" if code == 429 else "news source unreachable"
            with self.lock:
                self.error = f"{reason}; retrying in {int(self._backoff // 60)} min"
            log.warning("news fetch failed (%s): %s", code, type(exc).__name__)
            return
        self._backoff = 0.0
        with self.lock:
            self.items = items
            self.updated = datetime.now(timezone.utc)
            self.error = None
        self._score_missing()
        log.info("news: %d headlines", len(items))

    def state(self) -> dict:
        with self.lock:
            items = [{**d, **self._scores.get(d["title"], {"score": None, "label": None})} for d in self.items]
            scored = [d["score"] for d in items if d["score"] is not None]
            return {
                "items": items,
                "updated": self.updated.isoformat() if self.updated else None,
                "error": self.error,
                "sentiment_model": self._model_state,
                "mean_score": sum(scored) / len(scored) if scored else None,
                "counts": {k: sum(d["label"] == k for d in items) for k in ("positive", "neutral", "negative")},
            }
