from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from main import execute_daily_sync
from scraper.models import Article
from tests.test_vector_store import FakeVectorStoreBackend
from vector_store.chunking import ChunkingPolicy


class DailyJobTests(unittest.TestCase):
    def test_daily_sync_uploads_only_delta_and_writes_json_report(self) -> None:
        backend = FakeVectorStoreBackend()
        policy = ChunkingPolicy(max_tokens_per_chunk=50, max_overlap_tokens=10)
        initial_articles = [
            Article(
                article_id=1,
                title="First Guide",
                slug="1-first-guide",
                html_url="https://support.example.com/hc/en-us/articles/1-First-Guide",
                updated_at="2026-01-01T00:00:00Z",
                body_html="<h2>Intro</h2><p>Initial version.</p>",
            ),
            Article(
                article_id=2,
                title="Second Guide",
                slug="2-second-guide",
                html_url="https://support.example.com/hc/en-us/articles/2-Second-Guide",
                updated_at="2026-01-01T00:00:00Z",
                body_html="<h2>Intro</h2><p>Unchanged content.</p>",
            ),
        ]
        next_day_articles = [
            Article(
                article_id=1,
                title="First Guide",
                slug="1-first-guide",
                html_url="https://support.example.com/hc/en-us/articles/1-First-Guide",
                updated_at="2026-01-02T00:00:00Z",
                body_html="<h2>Intro</h2><p>Updated version.</p>",
            ),
            initial_articles[1],
            Article(
                article_id=3,
                title="Third Guide",
                slug="3-third-guide",
                html_url="https://support.example.com/hc/en-us/articles/3-Third-Guide",
                updated_at="2026-01-02T00:00:00Z",
                body_html="<h2>Intro</h2><p>Brand new article.</p>",
            ),
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            report_path = root / "artifacts" / "last_run.json"

            with patch("scraper.pipeline.ZendeskClient") as mock_client_cls:
                mock_client = mock_client_cls.return_value.__enter__.return_value
                mock_client.iter_published_articles.return_value = iter(initial_articles)
                first_report = execute_daily_sync(
                    backend=backend,
                    articles_directory=root / "day1",
                    store_name=None,
                    store_display_name="support-knowledge-base",
                    chunking_policy=policy,
                    max_workers=2,
                    report_path=report_path,
                )

            with patch("scraper.pipeline.ZendeskClient") as mock_client_cls:
                mock_client = mock_client_cls.return_value.__enter__.return_value
                mock_client.iter_published_articles.return_value = iter(next_day_articles)
                second_report = execute_daily_sync(
                    backend=backend,
                    articles_directory=root / "day2",
                    store_name=first_report.store_name,
                    store_display_name="support-knowledge-base",
                    chunking_policy=policy,
                    max_workers=2,
                    report_path=report_path,
                )

            saved_report = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual((first_report.added, first_report.updated, first_report.skipped), (2, 0, 0))
        self.assertEqual((second_report.added, second_report.updated, second_report.skipped), (1, 1, 1))
        self.assertEqual(second_report.total_store_documents, 3)
        self.assertEqual(saved_report["added"], 1)
        self.assertEqual(saved_report["updated"], 1)
        self.assertEqual(saved_report["skipped"], 1)
        self.assertEqual(saved_report["failed"], 0)


if __name__ == "__main__":
    unittest.main()
