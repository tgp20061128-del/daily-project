"""Tests for app/news_crawl.py (Day 13 integration).

No network: feeds are faked with httpx.MockTransport. Covers RSS +
Atom parsing, canonical-URL / normalized-title dedupe, one dead
feed not sinking the batch, and history merge via JSONL.
"""
import asyncio
import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.news_crawl import (
    NewsItem,
    canonical_url,
    crawl,
    dedupe,
    merge_with_history,
    normalize_title,
    parse_feed,
)

RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Feed A</title>
<item><title>New Model Released!</title>
<link>https://www.example.com/news/model/?utm_source=feed</link>
<pubDate>Mon, 08 Dec 2026 10:00:00 GMT</pubDate>
<description>&lt;p&gt;A &lt;b&gt;big&lt;/b&gt; model.&lt;/p&gt;</description></item>
<item><title>Second Story</title>
<link>https://example.com/news/second</link>
<pubDate>Sun, 07 Dec 2026 09:00:00 GMT</pubDate>
<description>Second.</description></item>
</channel></rss>"""

ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>Feed B</title>
<entry><title>new model released</title>
<link href="https://other.example.org/posts/model"/>
<updated>2026-12-08T11:00:00Z</updated>
<summary>Same story, other outlet.</summary></entry>
<entry><title>Unique Atom Post</title>
<link href="https://other.example.org/posts/unique"/>
<updated>2026-12-08T12:00:00Z</updated>
<summary>Only here.</summary></entry>
</feed>"""


def _transport(routes):
    def handler(request):
        body = routes.get(str(request.url))
        if body is None:
            return httpx.Response(500, text="boom")
        return httpx.Response(200, text=body,
                              headers={"Content-Type": "application/rss+xml"})
    return httpx.MockTransport(handler)


class TestCanonicalAndTitle(unittest.TestCase):
    def test_canonical_strips_www_tracking_slash_fragment(self):
        self.assertEqual(
            canonical_url("http://www.Example.com/a/b/?utm_source=x&id=3#top"),
            "https://example.com/a/b?id=3")

    def test_canonical_keeps_meaningful_query(self):
        self.assertNotEqual(canonical_url("https://e.com/a?id=1"),
                            canonical_url("https://e.com/a?id=2"))

    def test_normalize_title_folds_case_and_punctuation(self):
        self.assertEqual(normalize_title("New Model Released!"),
                         normalize_title("new model  released"))
        self.assertEqual(normalize_title("大模型 发布"), "大模型发布")


class TestParseFeed(unittest.TestCase):
    def test_rss_items_dates_and_clean_summary(self):
        items = parse_feed(RSS, "Feed A")
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0].source, "Feed A")
        self.assertEqual(items[0].published, "2026-12-08T10:00:00+00:00")
        self.assertEqual(items[0].summary, "A big model.")

    def test_atom_items_href_and_iso_date(self):
        items = parse_feed(ATOM, "Feed B")
        self.assertEqual(len(items), 2)
        self.assertEqual(items[1].url, "https://other.example.org/posts/unique")
        self.assertEqual(items[1].published, "2026-12-08T12:00:00+00:00")


class TestDedupe(unittest.TestCase):
    def test_same_canonical_url_dropped(self):
        items = [NewsItem("A", "https://www.e.com/x/?utm_source=f", "S1"),
                 NewsItem("B", "https://e.com/x", "S2")]
        self.assertEqual([i.title for i in dedupe(items)], ["A"])

    def test_same_normalized_title_dropped_first_wins(self):
        items = parse_feed(RSS, "Feed A") + parse_feed(ATOM, "Feed B")
        kept = dedupe(items)
        self.assertEqual([i.title for i in kept],
                         ["New Model Released!", "Second Story",
                          "Unique Atom Post"])
        self.assertEqual(kept[0].source, "Feed A")


class TestCrawl(unittest.TestCase):
    def test_concurrent_crawl_dedupes_across_feeds(self):
        feeds = [("Feed A", "https://a.example/rss"),
                 ("Feed B", "https://b.example/atom")]
        transport = _transport({"https://a.example/rss": RSS,
                                "https://b.example/atom": ATOM})
        items, errors = asyncio.run(crawl(feeds, transport=transport))
        self.assertEqual(errors, [])
        self.assertEqual(len(items), 3)  # 4 raw - 1 cross-feed dup

    def test_dead_feed_reported_others_still_land(self):
        feeds = [("Feed A", "https://a.example/rss"),
                 ("Dead", "https://dead.example/rss")]
        transport = _transport({"https://a.example/rss": RSS})
        items, errors = asyncio.run(crawl(feeds, transport=transport))
        self.assertEqual(len(items), 2)
        self.assertEqual(len(errors), 1)
        self.assertIn("Dead", errors[0])


class TestMergeHistory(unittest.TestCase):
    def test_merge_dedupes_against_history_and_sorts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "news.jsonl"
            first = merge_with_history(parse_feed(RSS, "Feed A"), out)
            self.assertEqual(len(first), 2)
            # Second crawl: same RSS + Atom (1 dup title, 1 new).
            second = merge_with_history(
                parse_feed(RSS, "Feed A") + parse_feed(ATOM, "Feed B"), out)
            self.assertEqual(len(second), 3)
            self.assertEqual(second[0].title, "Unique Atom Post")  # newest
            lines = out.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 3)
            self.assertEqual(json.loads(lines[0])["source"], "Feed B")

    def test_merge_creates_parent_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "data" / "news.jsonl"
            merged = merge_with_history(parse_feed(RSS, "Feed A"), out)
            self.assertEqual(len(merged), 2)
            self.assertTrue(out.exists())


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    unittest.main()
