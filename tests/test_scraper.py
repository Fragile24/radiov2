from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scraper.models import Article
from scraper.pipeline import run_scrape_pipeline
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
                        "title": "Draft Article",
                        "html_url": "https://support.example.com/hc/en-us/articles/101-Draft",
                        "updated_at": "2026-01-01T00:00:00Z",
                        "draft": True,
                        "body": "<p>Ignore draft</p>",
                    },
                    {
                        "id": 102,
                        "title": "Empty Body Article",
                        "html_url": "https://support.example.com/hc/en-us/articles/102-Empty",
                        "updated_at": "2026-01-01T00:00:00Z",
                        "draft": False,
                        "body": "   ",
                    },
                    {
                        "id": 103,
                        "title": "First Valid Article",
                        "html_url": "https://support.example.com/hc/en-us/articles/103-First-Valid",
                        "updated_at": "2026-01-02T00:00:00Z",
                        "draft": False,
                        "body": "<p>First valid body.</p>",
                    },
                ],
                "next_page": page_two_url,
            },
            page_two_url: {
                "articles": [
                    {
                        "id": 104,
                        "title": "Second Valid Article",
                        "html_url": "https://support.example.com/hc/en-us/articles/104-Second-Valid",
                        "updated_at": "2026-01-03T00:00:00Z",
                        "draft": False,
                        "body": "<p>Second valid body.</p>",
                    },
                    {
                        "id": 105,
                        "title": "Third Valid Article",
                        "html_url": "https://support.example.com/hc/en-us/articles/105-Third-Valid",
                        "updated_at": "2026-01-04T00:00:00Z",
                        "draft": False,
                        "body": "<p>Third valid body.</p>",
                    },
                ],
                "next_page": page_three_url,
            },
        }

        with FakeZendeskClient(pages) as client:
            articles = client.fetch_published_articles(limit=2)

        self.assertEqual([article.article_id for article in articles], [103, 104])
        self.assertEqual(client.requested_urls, [page_one_url, page_two_url])

    def test_pipeline_writes_valid_markdown_and_skips_noise_only_articles(self) -> None:
        valid_article = Article(
            article_id=301,
            title="YouTube Setup",
            slug="301-youtube-setup",
            html_url="https://support.example.com/hc/en-us/articles/301-YouTube-Setup",
            updated_at="2026-01-05T00:00:00Z",
            body_html="<h2>Steps</h2><p>Paste link.</p>",
        )
        noise_article = Article(
            article_id=302,
            title="Empty After Clean",
            slug="302-empty-after-clean",
            html_url="https://support.example.com/hc/en-us/articles/302-Empty",
            updated_at="2026-01-05T00:00:00Z",
            body_html="<nav>Menu</nav><footer>Only footer</footer>",
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            with patch("scraper.pipeline.ZendeskClient") as mock_client_cls:
                mock_client = mock_client_cls.return_value.__enter__.return_value
                mock_client.iter_published_articles.return_value = iter(
                    [valid_article, noise_article]
                )
                summary = run_scrape_pipeline(output_directory=output_dir)

            created_files = sorted(path.name for path in output_dir.glob("*.md"))
            written_content = (output_dir / "301-youtube-setup.md").read_text(encoding="utf-8")

        self.assertEqual(summary.fetched_count, 2)
        self.assertEqual(summary.saved_count, 1)
        self.assertEqual(summary.skipped_count, 1)
        self.assertEqual(created_files, ["301-youtube-setup.md"])
        self.assertIn("Article URL: https://support.example.com/hc/en-us/articles/301-YouTube-Setup", written_content)
        self.assertIn("## Steps\n\nPaste link.\n", written_content)


if __name__ == "__main__":
    unittest.main()
