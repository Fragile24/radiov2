from __future__ import annotations

import unittest

from scraper.markdown_converter import convert_html_to_markdown
from scraper.models import Article, build_article_slug, render_article_document
from scraper.zendesk_client import ZendeskClient


class FakeZendeskClient(ZendeskClient):
    def __init__(self, pages: dict[str, dict]) -> None:
        super().__init__(base_url="https://support.example.com", locale="en-us", per_page=2)
        self.pages = pages
        self.requested_urls: list[str] = []

    def _fetch_json(self, url: str) -> dict:
        self.requested_urls.append(url)
        return self.pages[url]


class ScraperTests(unittest.TestCase):
    def test_strips_noise_and_preserves_headings_relative_links_and_code(self) -> None:
        raw_html = (
            "<header><nav><a href='/'>Home</a></nav></header>"
            "<div class='ad-banner'>Promo</div>"
            "<script>alert('x')</script>"
            "<main>"
            "<div class='rich-content-viewer_headerTwo__3f-vr'>"
            "<h1><strong>Setup\u00a0Guide</strong></h1>"
            "<p>See <a href='#Steps'>Steps</a> or "
            "<a href='/hc/en-us/articles/360051014713'>YouTube</a>.</p>"
            "<p>Send <code>POST</code> JSON:</p>"
            "<pre class='wysiwyg-code-block'><code class='language-json'>"
            '{\n  "ok": true\n}\n'
            "</code></pre>"
            "</div>"
            "</main>"
            "<footer>Copyright</footer>"
        )

        markdown = convert_html_to_markdown(raw_html)

        self.assertEqual(
            markdown,
            "## Setup Guide\n\n"
            "See [Steps](#Steps) or [YouTube](/hc/en-us/articles/360051014713).\n\n"
            "Send `POST` JSON:\n\n"
            "```json\n"
            '{\n  "ok": true\n}\n'
            "```\n",
        )

    def test_converts_lists_callouts_tables_and_wysiwyg_emphasis(self) -> None:
        raw_html = (
            "<ul>"
            "<li><span class='wysiwyg-underline'><strong>Step 1</strong></span><strong>:</strong> "
            "Click <strong>P</strong><strong>review</strong>"
            "<ul><li>Check output</li></ul>"
            "</li>"
            "</ul>"
            "<figure class='wysiwyg-table'><table><tbody>"
            "<tr><td><p><strong>NOTE</strong></p></td></tr>"
            "<tr><td>Applies to all plans.</td></tr>"
            "</tbody></table></figure>"
            "<table>"
            "<thead><tr><th>Plan</th><th>Limit</th></tr></thead>"
            "<tbody><tr><td>Pro | Plus</td><td>100</td></tr></tbody>"
            "</table>"
        )

        markdown = convert_html_to_markdown(raw_html)

        self.assertEqual(
            markdown,
            "- **Step 1:** Click **Preview**\n"
            "  - Check output\n\n"
            "> **NOTE**\n"
            ">\n"
            "> Applies to all plans.\n\n"
            "| Plan | Limit |\n"
            "| --- | --- |\n"
            "| Pro \\| Plus | 100 |\n",
        )

    def test_renders_article_document_with_slug_and_article_url(self) -> None:
        slug = build_article_slug(
            html_url="https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns",
            article_id=360051014713,
            title="How to Use YouTube with OptiSigns",
        )
        article = Article(
            article_id=360051014713,
            title="How to Use YouTube with OptiSigns",
            slug=slug,
            html_url="https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns",
            updated_at="2026-12-11T18:06:45Z",
            body_html="<p>Play YouTube videos.</p>",
        )

        document = render_article_document(article, convert_html_to_markdown(article.body_html))

        self.assertEqual(slug, "360051014713-how-to-use-youtube-with-optisigns")
        self.assertEqual(
            document,
            "# How to Use YouTube with OptiSigns\n\n"
            "Article URL: https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns\n"
            "Last Updated: 2026-12-11T18:06:45Z\n\n"
            "---\n\n"
            "Play YouTube videos.\n",
        )

    def test_paginates_filters_drafts_and_empty_bodies_and_respects_limit(self) -> None:
        page_one_url = (
            "https://support.example.com/api/v2/help_center/en-us/articles.json?per_page=2"
        )
        page_two_url = (
            "https://support.example.com/api/v2/help_center/en-us/articles.json?page=2&per_page=2"
        )
        page_three_url = (
            "https://support.example.com/api/v2/help_center/en-us/articles.json?page=3&per_page=2"
        )
        pages = {
            page_one_url: {
                "articles": [
                    {
                        "id": 101,
                        "title": "Draft",
                        "html_url": "https://support.example.com/hc/en-us/articles/101-Draft",
                        "updated_at": "2026-01-01T00:00:00Z",
                        "draft": True,
                        "body": "<p>Ignore</p>",
                    },
                    {
                        "id": 102,
                        "title": "Empty",
                        "html_url": "https://support.example.com/hc/en-us/articles/102-Empty",
                        "updated_at": "2026-01-01T00:00:00Z",
                        "draft": False,
                        "body": "   ",
                    },
                    {
                        "id": 103,
                        "title": "First",
                        "html_url": "https://support.example.com/hc/en-us/articles/103-First",
                        "updated_at": "2026-01-02T00:00:00Z",
                        "draft": False,
                        "body": "<p>Valid one.</p>",
                    },
                ],
                "next_page": page_two_url,
            },
            page_two_url: {
                "articles": [
                    {
                        "id": 104,
                        "title": "Second",
                        "html_url": "https://support.example.com/hc/en-us/articles/104-Second",
                        "updated_at": "2026-01-03T00:00:00Z",
                        "draft": False,
                        "body": "<p>Valid two.</p>",
                    },
                    {
                        "id": 105,
                        "title": "Third",
                        "html_url": "https://support.example.com/hc/en-us/articles/105-Third",
                        "updated_at": "2026-01-04T00:00:00Z",
                        "draft": False,
                        "body": "<p>Valid three.</p>",
                    },
                ],
                "next_page": page_three_url,
            },
        }

        with FakeZendeskClient(pages) as client:
            articles = client.fetch_published_articles(limit=2)

        self.assertEqual([article.article_id for article in articles], [103, 104])
        self.assertEqual(client.requested_urls, [page_one_url, page_two_url])


if __name__ == "__main__":
    unittest.main()
