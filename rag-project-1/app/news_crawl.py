"""Async AI-news crawler with dedupe (Day 13 integration).

Week 2 tools wired together:
- Day 10 ``run_concurrent``: fetch all feeds concurrently with a cap;
  one dead feed lands in its own BatchResult, the rest still land.
- Day 9 ``iter_jsonl``: stream the previous crawl file to dedupe
  against history without loading it whole.
- Day 11 ``atomic_write_text`` + ``TimedBlock``: results replace the
  old file atomically; the crawl is timed and logged.
- Day 8 ``memoize`` idea, applied plainly: canonical-URL and
  normalized-title sets are the dedupe keys.

Dedupe rule: same canonical URL (tracking params stripped) OR same
normalized title (case/punctuation/whitespace folded) = duplicate.
First occurrence wins; feeds are ordered by authority, so the
earlier feed's copy is the one kept. Output is JSONL sorted by
published date descending (undated items last), one item per line:
{title, url, source, published, summary}.
"""
import argparse
import asyncio
import html
import json
import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from app.async_client import BROWSER_UA, run_concurrent
from app.contexts import (
    TimedBlock,
    atomic_write_text,
    sanitized_no_proxy,
    temporary_env,
)
from app.streaming import iter_jsonl

logger = logging.getLogger(__name__)

BASE = Path(__file__).resolve().parent.parent
DEFAULT_OUT = BASE / "data" / "news.jsonl"

# Ordered by authority: dedupe keeps the first copy seen.
DEFAULT_FEEDS: list[tuple[str, str]] = [
    ("arXiv cs.AI", "https://export.arxiv.org/rss/cs.AI"),
    ("OpenAI", "https://openai.com/blog/rss.xml"),
    ("Google DeepMind", "https://deepmind.google/blog/rss.xml"),
    ("Hugging Face", "https://huggingface.co/blog/feed.xml"),
    ("MIT Technology Review",
     "https://www.technologyreview.com/topic/artificial-intelligence/feed"),
]

_TRACKING_PARAMS = {"utm_source", "utm_medium", "utm_campaign",
                    "utm_term", "utm_content", "ref", "source"}


@dataclass
class NewsItem:
    title: str
    url: str
    source: str
    published: str | None = None  # ISO 8601 UTC, None if feed omits it
    summary: str = ""


def canonical_url(url: str) -> str:
    """Fold a URL to its dedupe key: https, no www, no tracking
    params, no trailing slash, no fragment."""
    parts = urlsplit(url.strip())
    host = parts.netloc.lower().removeprefix("www.")
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query)
                       if k.lower() not in _TRACKING_PARAMS])
    path = parts.path.rstrip("/") or "/"
    return urlunsplit(("https", host, path, query, ""))


def normalize_title(title: str) -> str:
    """Fold a title to its dedupe key: lowercase, punctuation and
    whitespace collapsed away (CJK characters kept)."""
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", title.lower())


def _clean_text(raw: str | None, limit: int = 300) -> str:
    if not raw:
        return ""
    text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    return re.sub(r"\s+", " ", text).strip()[:limit]


def _parse_date(raw: str | None) -> str | None:
    if not raw:
        return None
    raw = raw.strip()
    try:  # RFC 822 (RSS pubDate)
        dt = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        try:  # ISO 8601 (Atom updated/published)
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_feed(xml_text: str, source: str) -> list[NewsItem]:
    """Parse RSS 2.0 or Atom into NewsItems (stdlib XML only)."""
    root = ET.fromstring(xml_text)
    items: list[NewsItem] = []
    for node in root.iter():
        if _local(node.tag) not in ("item", "entry"):
            continue
        fields: dict[str, str] = {}
        link = ""
        for child in node:
            name = _local(child.tag)
            if name == "link":
                # RSS: text content; Atom: href attribute.
                link = (child.text or child.get("href") or "").strip()
            elif name in ("title", "pubDate", "published", "updated",
                          "description", "summary") and child.text:
                fields.setdefault(name, child.text.strip())
        title = _clean_text(fields.get("title"), limit=500)
        if not title or not link:
            continue
        items.append(NewsItem(
            title=title,
            url=link,
            source=source,
            published=_parse_date(fields.get("pubDate")
                                  or fields.get("published")
                                  or fields.get("updated")),
            summary=_clean_text(fields.get("description")
                                or fields.get("summary")),
        ))
    return items


def dedupe(items: list[NewsItem],
           seen_urls: set[str] | None = None,
           seen_titles: set[str] | None = None) -> list[NewsItem]:
    """Drop duplicates by canonical URL or normalized title.

    ``seen_*`` seed the keys from history; they are updated in
    place so callers can chain batches.
    """
    urls = seen_urls if seen_urls is not None else set()
    titles = seen_titles if seen_titles is not None else set()
    kept: list[NewsItem] = []
    for item in items:
        url_key = canonical_url(item.url)
        title_key = normalize_title(item.title)
        if url_key in urls or (title_key and title_key in titles):
            continue
        urls.add(url_key)
        if title_key:
            titles.add(title_key)
        kept.append(item)
    return kept


async def _fetch_feed(client: httpx.AsyncClient, source: str,
                      url: str) -> list[NewsItem]:
    resp = await client.get(url)
    resp.raise_for_status()
    return parse_feed(resp.text, source)


async def crawl(feeds: list[tuple[str, str]] | None = None,
                limit: int = 5, timeout: float = 20.0, per_feed: int = 50,
                transport: httpx.BaseTransport | None = None,
                ) -> tuple[list[NewsItem], list[str]]:
    """Fetch every feed concurrently; return (deduped items, errors).

    A failing feed is reported in ``errors`` and never sinks the
    batch (Day 10 BatchResult contract).
    """
    feeds = feeds or DEFAULT_FEEDS
    # httpx parses NO_PROXY at construction; sanitize only for that
    # moment and restore the process env right after (Day 11).
    clean = sanitized_no_proxy()
    with temporary_env(NO_PROXY=clean, no_proxy=clean):
        client = httpx.AsyncClient(
            transport=transport, timeout=timeout, follow_redirects=True,
            headers={"User-Agent": BROWSER_UA})
    async with client:
        results = await run_concurrent(
            [_fetch_feed(client, source, url) for source, url in feeds],
            limit=limit)
    items: list[NewsItem] = []
    errors: list[str] = []
    for (source, _url), result in zip(feeds, results):
        if result.ok:
            # Feeds list newest first; cap history-heavy feeds
            # (Hugging Face ships ~930 posts) to the recent slice.
            kept = result.value[:per_feed]
            logger.info("%s: %s items (kept %s)", source,
                        len(result.value), len(kept))
            items.extend(kept)
        else:
            err = f"{type(result.error).__name__}: {result.error}"
            errors.append(f"{source}: {err}")
            logger.warning("%s failed: %s", source, err)
    return dedupe(items), errors


def merge_with_history(new_items: list[NewsItem],
                       out_path: Path) -> list[NewsItem]:
    """Prepend new items to the stored JSONL, deduped against it,
    sorted newest first, written back atomically. Returns the
    full merged list; ``len(merged) - len(history)`` is the number
    of genuinely new items."""
    history: list[NewsItem] = []
    if out_path.exists():
        for row in iter_jsonl(out_path):
            history.append(NewsItem(
                title=row["title"], url=row["url"], source=row["source"],
                published=row.get("published"),
                summary=row.get("summary", "")))
    seen_urls = {canonical_url(i.url) for i in history}
    seen_titles = {normalize_title(i.title) for i in history}
    fresh = dedupe(new_items, seen_urls, seen_titles)
    merged = fresh + history
    merged.sort(key=lambda i: i.published or "", reverse=True)
    with atomic_write_text(out_path) as f:
        for item in merged:
            f.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
    logger.info("history %s + fresh %s = %s -> %s",
                len(history), len(fresh), len(merged), out_path)
    return merged


async def _amain(out_path: Path, limit: int) -> int:
    with TimedBlock("news crawl", logger):
        items, errors = await crawl(limit=limit)
    if not items and errors:
        logger.error("all feeds failed: %s", "; ".join(errors))
        return 1
    merged = merge_with_history(items, out_path)
    for item in merged[:10]:
        print(f"[{item.published or 'undated'}] ({item.source}) "
              f"{item.title}")
    print(f"total {len(merged)} items in {out_path}"
          + (f"; feed errors: {errors}" if errors else ""))
    return 0


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(
        description="Async-crawl AI news feeds, dedupe, store as JSONL.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--limit", type=int, default=5,
                        help="max concurrent feed fetches")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_amain(args.out, args.limit)))


if __name__ == "__main__":
    main()
