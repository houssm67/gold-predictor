"""Tests for the live news parser."""
from __future__ import annotations

from src.news_live import parse_rss

RSS = """<?xml version="1.0"?><rss><channel>
<item><title>Gold rises as dollar slips - Reuters</title><link>https://example.com/a</link>
  <pubDate>Wed, 09 Dec 2026 12:00:00 GMT</pubDate><source url="https://reuters.com">Reuters</source></item>
<item><title>Gold rises as dollar slips - Yahoo</title><link>https://example.com/b</link>
  <pubDate>Wed, 09 Dec 2026 11:00:00 GMT</pubDate><source url="https://yahoo.com">Yahoo</source></item>
<item><title>&lt;script&gt;x&lt;/script&gt; gold - Site</title><link>javascript:alert(1)</link>
  <pubDate>Wed, 09 Dec 2026 13:00:00 GMT</pubDate><source url="https://s.com">Site</source></item>
<item><title>No date</title><link>https://example.com/c</link></item>
</channel></rss>"""


def test_parse_rss_strips_source_dedupes_and_sorts():
    items = parse_rss(RSS)
    titles = [d["title"] for d in items]
    assert titles == ["<script>x</script> gold", "Gold rises as dollar slips"]  # newest first, duplicate dropped
    assert items[1]["source"] == "Reuters"
    assert items[1]["published"].startswith("2026-12-09T12:00:00")


def test_parse_rss_rejects_non_http_links():
    items = parse_rss(RSS)
    assert items[0]["link"] == ""  # javascript: link removed; the page also HTML-escapes titles
