"""Date-specific The Hindu RSS collection and cached article snapshots."""

from __future__ import annotations

import email.utils
import html
import json
import re
import ssl
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path

try:
    import certifi
except ImportError:  # system CA certificates are often enough on Linux
    certifi = None

FEEDS = {
    "sports": ["sport", "sport/cricket", "sport/football", "sport/tennis"],
    "entertainment": ["entertainment", "entertainment/movies", "entertainment/music"],
    "current_affairs": ["news/national", "news/international", "business", "business/Economy",
                        "business/Industry", "business/markets", "sci-tech", "sci-tech/technology",
                        "sci-tech/science"],
}
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; LocalCrosswordResearch/0.1)"}


def clean_text(text: str) -> str:
    """Remove page furniture while preserving every usable news paragraph."""
    boilerplate = (
        "subscribed with another email", "account subscription benefits", "published -",
        "terms & conditions", "comments have to be in english", "we have migrated to a new",
        "users can access their older comments", "unlock these with subscription",
    )
    paragraphs = []
    for line in text.splitlines():
        line = " ".join(line.split())
        if line and not line.lower().startswith(boilerplate) and line not in paragraphs:
            paragraphs.append(line)
    return "\n".join(paragraphs)


def _get(url: str, tries: int = 3) -> bytes:
    context = ssl.create_default_context(cafile=certifi.where()) if certifi else ssl.create_default_context()
    last = None
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=20, context=context) as response:
                return response.read(2_000_000)
        except (urllib.error.URLError, TimeoutError) as exc:
            last = exc
            if attempt < tries - 1:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Could not fetch {url}: {last}")


class _Paragraphs(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hidden = 0
        self.in_p = False
        self.current = []
        self.paragraphs = []
        self.published = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in {"script", "style", "nav", "footer", "header"}:
            self.hidden += 1
        if tag == "meta" and (attrs.get("property") in {"article:published_time", "datePublished"}
                              or attrs.get("name") in {"date", "pubdate", "datePublished"}):
            self.published = attrs.get("content", self.published)
        if tag == "time" and attrs.get("datetime") and not self.published:
            self.published = attrs["datetime"]
        if tag == "p" and not self.hidden:
            self.in_p = True
            self.current = []

    def handle_endtag(self, tag):
        if tag == "p" and self.in_p:
            text = " ".join("".join(self.current).split())
            if len(text) >= 40:
                self.paragraphs.append(text)
            self.in_p = False
        if tag in {"script", "style", "nav", "footer", "header"} and self.hidden:
            self.hidden -= 1

    def handle_data(self, data):
        if self.in_p and not self.hidden:
            self.current.append(data)


def collect(dates: list[str], cache_dir: Path, *, per_topic: int = 16) -> dict[str, int]:
    """Fetch RSS items and article text; merge snapshots keyed by publication date."""
    requested = set(dates)
    cache_dir.mkdir(parents=True, exist_ok=True)
    by_date = defaultdict(dict)
    for topic, sections in FEEDS.items():
        for section in sections:
            url = f"https://www.thehindu.com/{section}/feeder/default.rss"
            try:
                root = ET.fromstring(_get(url))
            except (RuntimeError, ET.ParseError) as exc:
                print(f"Feed skipped: {section}: {exc}")
                continue
            for item in root.findall("./channel/item"):
                link = (item.findtext("link") or "").strip()
                title = html.unescape((item.findtext("title") or "").strip())
                try:
                    day = email.utils.parsedate_to_datetime(item.findtext("pubDate") or "").date().isoformat()
                except (ValueError, TypeError):
                    continue
                if day not in requested or not link.startswith("https://www.thehindu.com/") or not title:
                    continue
                description = html.unescape(re.sub(r"<[^>]+>", " ", item.findtext("description") or ""))
                by_date[day].setdefault(link, {"title": title, "url": link, "published_date": day,
                                               "topic": topic, "summary": " ".join(description.split()), "text": ""})
    counts = {}
    for day in dates:
        path = cache_dir / f"{day}.json"
        existing = {a["url"]: a for a in json.loads(path.read_text())} if path.exists() else {}
        selected = defaultdict(int)
        for article in existing.values():
            selected[article["topic"]] += 1
        for article in by_date[day].values():
            if article["url"] in existing or selected[article["topic"]] >= per_topic:
                continue
            try:
                parser = _Paragraphs()
                parser.feed(_get(article["url"]).decode("utf-8", errors="replace"))
                # RSS publication day is authoritative; reject a contradictory page date.
                if parser.published and re.match(r"\d{4}-\d{2}-\d{2}", parser.published):
                    if parser.published[:10] != day:
                        continue
                article["text"] = clean_text("\n".join(parser.paragraphs[:30]))[:6000]
            except (RuntimeError, ValueError) as exc:
                print(f"Article text unavailable: {article['url']}: {exc}")
            if not article["text"]:
                continue
            existing[article["url"]] = article
            selected[article["topic"]] += 1
        path.write_text(json.dumps(list(existing.values()), ensure_ascii=False, indent=2) + "\n")
        counts[day] = len(existing)
    return counts


def load(day: str, cache_dir: Path) -> list[dict]:
    path = cache_dir / f"{day}.json"
    if not path.exists():
        raise FileNotFoundError(f"No news snapshot for {day}. Run collect while RSS still contains that day.")
    articles = json.loads(path.read_text())
    valid = []
    for article in articles:
        if article.get("published_date") != day or not article.get("url", "").startswith("http"):
            continue
        cleaned = clean_text(article.get("text", ""))
        if cleaned:
            valid.append({**article, "text": cleaned})
    if len(valid) < 8:
        raise ValueError(f"Only {len(valid)} usable articles for {day}; need at least 8")
    return valid
