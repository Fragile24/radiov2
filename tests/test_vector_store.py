from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from google.genai import errors, types

from main import execute_daily_sync
from scraper.models import Article
from vector_store.assistant import Citation, extract_assistant_reply
from vector_store.chunking import (
    ChunkingPolicy,
    LocalMarkdownArticle,
    estimate_chunk_count,
)
from vector_store.gemini_store import (
    GeminiFileSearchStore,
    RemoteDocument,
    StoreSnapshot,
)
from vector_store.uploader import sync_markdown_directory_to_store


class FakeVectorStoreBackend:
    def __init__(self, failing_slugs: set[str] | None = None) -> None:
        self.store_name = "fileSearchStores/test-store"
        self.display_name = "support-knowledge-base"
        self.documents: dict[str, RemoteDocument] = {}
        self.counter = 0
        self.failing_slugs = failing_slugs or set()
        self.operation_log: list[tuple[str, str]] = []

    def resolve_or_create_store(
        self,
        store_name: str | None,
        display_name: str,
    ) -> StoreSnapshot:
        if store_name:
            self.store_name = store_name
        self.display_name = display_name
        return self.get_store_snapshot(self.store_name)

    def get_store_snapshot(self, store_name: str) -> StoreSnapshot:
        return StoreSnapshot(
            name=store_name,
            display_name=self.display_name,
            active_documents_count=len(self.documents),
            failed_documents_count=0,
            size_bytes=len(self.documents) * 1024,
        )

    def list_documents_by_slug(
        self,
        store_name: str,
    ) -> dict[str, list[RemoteDocument]]:
        grouped: dict[str, list[RemoteDocument]] = {}
        for document in self.documents.values():
            grouped.setdefault(document.slug, []).append(document)
        return grouped

    def upload_article(
        self,
        store_name: str,
        article: LocalMarkdownArticle,
        chunking_policy: ChunkingPolicy,
    ) -> str:
        self.operation_log.append(("upload", article.slug))
        if article.slug in self.failing_slugs:
            raise RuntimeError("Simulated API error")
        self.counter += 1
        doc_name = f"{store_name}/documents/doc-{self.counter}"
        self.documents[doc_name] = RemoteDocument(
            name=doc_name,
            slug=article.slug,
            content_hash=article.content_hash,
            estimated_chunks=article.estimated_chunks,
        )
        return doc_name

    def delete_document(self, document_name: str) -> None:
        self.operation_log.append(("delete", document_name))
        self.documents.pop(document_name, None)


def build_api_error(status_code: int, message: str) -> errors.APIError:
    return errors.APIError(
        code=status_code,
        response_json={"error": {"code": status_code, "message": message}},
    )


class VectorStoreTests(unittest.TestCase):
    def test_estimates_chunk_count_at_overlap_boundaries(self) -> None:
        policy = ChunkingPolicy(max_tokens_per_chunk=10, max_overlap_tokens=2)

        self.assertEqual(estimate_chunk_count("", policy), 0)
        self.assertEqual(estimate_chunk_count(" ".join(["word"] * 10), policy), 1)
        self.assertEqual(estimate_chunk_count(" ".join(["word"] * 11), policy), 2)
        self.assertEqual(estimate_chunk_count(" ".join(["word"] * 19), policy), 3)

    def test_daily_sync_uploads_only_delta_in_safe_order_and_writes_report(self) -> None:
        backend = FakeVectorStoreBackend()
        policy = ChunkingPolicy(max_tokens_per_chunk=50, max_overlap_tokens=10)
        day_one = [
            Article(
                article_id=1,
                title="First Guide",
                slug="1-first-guide",
                html_url="https://support.example.com/hc/en-us/articles/1-First-Guide",
                updated_at="2026-01-01T00:00:00Z",
                body_html="<p>Initial version.</p>",
            ),
            Article(
                article_id=2,
                title="Second Guide",
                slug="2-second-guide",
                html_url="https://support.example.com/hc/en-us/articles/2-Second-Guide",
                updated_at="2026-01-01T00:00:00Z",
                body_html="<p>Unchanged content.</p>",
            ),
        ]
        day_two = [
            Article(
                article_id=1,
                title="First Guide",
                slug="1-first-guide",
                html_url="https://support.example.com/hc/en-us/articles/1-First-Guide",
                updated_at="2026-01-02T00:00:00Z",
                body_html="<p>Updated version.</p>",
            ),
            day_one[1],
            Article(
                article_id=3,
                title="Third Guide",
                slug="3-third-guide",
                html_url="https://support.example.com/hc/en-us/articles/3-Third-Guide",
                updated_at="2026-01-02T00:00:00Z",
                body_html="<p>New article.</p>",
            ),
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            report_path = root / "artifacts" / "last_run.json"

            with patch("scraper.pipeline.ZendeskClient") as mock_client_cls:
                mock_client_cls.return_value.__enter__.return_value.iter_published_articles.return_value = iter(day_one)
                first_report = execute_daily_sync(
                    backend=backend,
                    articles_directory=root / "day1",
                    store_name=None,
                    store_display_name="support-knowledge-base",
                    chunking_policy=policy,
                    max_workers=1,
                    report_path=report_path,
                )

            backend.operation_log.clear()

            with patch("scraper.pipeline.ZendeskClient") as mock_client_cls:
                mock_client_cls.return_value.__enter__.return_value.iter_published_articles.return_value = iter(day_two)
                second_report = execute_daily_sync(
                    backend=backend,
                    articles_directory=root / "day2",
                    store_name=first_report.store_name,
                    store_display_name="support-knowledge-base",
                    chunking_policy=policy,
                    max_workers=1,
                    report_path=report_path,
                )

            saved_report = json.loads(report_path.read_text(encoding="utf-8"))

        self.assertEqual((first_report.added, first_report.updated, first_report.skipped), (2, 0, 0))
        self.assertEqual((second_report.added, second_report.updated, second_report.skipped), (1, 1, 1))
        self.assertEqual(second_report.total_store_documents, 3)
        self.assertEqual(saved_report["added"], 1)
        self.assertEqual(saved_report["updated"], 1)
        self.assertEqual(saved_report["skipped"], 1)
        self.assertEqual(
            backend.operation_log[:2],
            [
                ("upload", "1-first-guide"),
                ("delete", "fileSearchStores/test-store/documents/doc-1"),
            ],
        )

    def test_failed_update_preserves_existing_remote_document(self) -> None:
        policy = ChunkingPolicy(max_tokens_per_chunk=20, max_overlap_tokens=4)
        backend = FakeVectorStoreBackend()

        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            article_file = directory / "article-one.md"
            article_file.write_text("# One\n\nArticle URL: https://example.com/1\n\n---\n\nOriginal.\n", encoding="utf-8")
            sync_markdown_directory_to_store(
                backend=backend,
                articles_directory=directory,
                store_name=None,
                store_display_name="support-knowledge-base",
                chunking_policy=policy,
                max_workers=1,
            )
            original_docs = set(backend.documents.keys())

            backend.failing_slugs.add("article-one")
            article_file.write_text("# One\n\nArticle URL: https://example.com/1\n\n---\n\nChanged.\n", encoding="utf-8")
            failed_run = sync_markdown_directory_to_store(
                backend=backend,
                articles_directory=directory,
                store_name=backend.store_name,
                store_display_name="support-knowledge-base",
                chunking_policy=policy,
                max_workers=1,
            )

        self.assertEqual(failed_run.failed_count, 1)
        self.assertEqual(set(backend.documents.keys()), original_docs)

    def test_retries_transient_429_and_fails_fast_on_400(self) -> None:
        with patch("vector_store.gemini_store.genai.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client_cls.return_value = mock_client
            store = GeminiFileSearchStore(
                api_key="test-key",
                poll_interval_seconds=0.0,
                operation_timeout_seconds=1.0,
                max_retries=2,
            )

        mock_client.file_search_stores.get.side_effect = [
            build_api_error(429, "Rate limit exceeded"),
            types.FileSearchStore(name="fileSearchStores/s1", display_name="support-knowledge-base"),
        ]
        with patch("vector_store.gemini_store.time.sleep") as mock_sleep:
            snapshot = store.get_store_snapshot("fileSearchStores/s1")
        self.assertEqual(snapshot.name, "fileSearchStores/s1")
        self.assertEqual(mock_client.file_search_stores.get.call_count, 2)
        mock_sleep.assert_called_once()

        mock_client.file_search_stores.get.reset_mock()
        mock_client.file_search_stores.get.side_effect = build_api_error(400, "API key not valid")
        with patch("vector_store.gemini_store.time.sleep") as mock_sleep:
            with self.assertRaises(errors.APIError):
                store.get_store_snapshot("fileSearchStores/s1")
        self.assertEqual(mock_client.file_search_stores.get.call_count, 1)
        mock_sleep.assert_not_called()

    def test_extracts_answer_and_deduplicates_citations_by_url(self) -> None:
        youtube_url = "https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns"
        chunk_one = SimpleNamespace(
            type="file_citation",
            source="Chunk 1",
            file_name="fileSearchStores/s1/documents/d1",
            custom_metadata={"article_url": youtube_url},
        )
        chunk_two = SimpleNamespace(
            type="file_citation",
            source="Chunk 2",
            file_name="fileSearchStores/s1/documents/d1",
            custom_metadata={"article_url": youtube_url},
        )
        interaction = SimpleNamespace(
            id="int-1",
            output_text="",
            steps=[
                SimpleNamespace(
                    type="model_output",
                    content=[
                        SimpleNamespace(
                            type="text",
                            text="- Add YouTube app in Files/Assets.",
                            annotations=[chunk_one, chunk_two],
                        )
                    ],
                )
            ],
        )

        reply = extract_assistant_reply(interaction)

        self.assertEqual(reply.answer_text, "- Add YouTube app in Files/Assets.")
        self.assertEqual(
            reply.citations,
            (
                Citation(
                    source="Chunk 1",
                    file_name="fileSearchStores/s1/documents/d1",
                    article_url=youtube_url,
                ),
            ),
        )


if __name__ == "__main__":
    unittest.main()
