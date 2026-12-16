from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from google.genai import errors, types

from vector_store.assistant import Citation, extract_assistant_reply

from vector_store.chunking import (
    ChunkingPolicy,
    LocalMarkdownArticle,
    estimate_chunk_count,
    load_markdown_article,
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
    def test_estimates_chunk_count_at_exact_overlap_boundaries(self) -> None:
        policy = ChunkingPolicy(max_tokens_per_chunk=10, max_overlap_tokens=2)

        self.assertEqual(estimate_chunk_count("", policy), 0)
        self.assertEqual(estimate_chunk_count("one two three", policy), 1)
        self.assertEqual(estimate_chunk_count(" ".join(["word"] * 10), policy), 1)
        self.assertEqual(estimate_chunk_count(" ".join(["word"] * 11), policy), 2)
        self.assertEqual(estimate_chunk_count(" ".join(["word"] * 18), policy), 2)
        self.assertEqual(estimate_chunk_count(" ".join(["word"] * 19), policy), 3)

    def test_adds_new_files_and_skips_unchanged_files_on_repeat_run(self) -> None:
        policy = ChunkingPolicy(max_tokens_per_chunk=20, max_overlap_tokens=4)
        backend = FakeVectorStoreBackend()

        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            (directory / "article-one.md").write_text(
                "# One\n\nArticle URL: https://example.com/1\n\n---\n\nBody one.\n",
                encoding="utf-8",
            )
            (directory / "article-two.md").write_text(
                "# Two\n\nArticle URL: https://example.com/2\n\n---\n\nBody two.\n",
                encoding="utf-8",
            )

            first_run = sync_markdown_directory_to_store(
                backend=backend,
                articles_directory=directory,
                store_name=None,
                store_display_name="support-knowledge-base",
                chunking_policy=policy,
                max_workers=2,
            )
            second_run = sync_markdown_directory_to_store(
                backend=backend,
                articles_directory=directory,
                store_name=first_run.store_name,
                store_display_name="support-knowledge-base",
                chunking_policy=policy,
                max_workers=2,
            )

        self.assertEqual(first_run.added_count, 2)
        self.assertEqual(first_run.embedded_files_count, 2)
        self.assertEqual(first_run.embedded_chunks_count, 2)
        self.assertEqual(second_run.added_count, 0)
        self.assertEqual(second_run.updated_count, 0)
        self.assertEqual(second_run.skipped_count, 2)
        self.assertEqual(second_run.embedded_files_count, 0)
        self.assertEqual(second_run.total_store_chunks, 2)

    def test_updates_changed_article_by_uploading_before_deleting_old_document(self) -> None:
        policy = ChunkingPolicy(max_tokens_per_chunk=20, max_overlap_tokens=4)
        backend = FakeVectorStoreBackend()

        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            article_file = directory / "article-one.md"
            article_file.write_text(
                "# One\n\nArticle URL: https://example.com/1\n\n---\n\nOriginal body.\n",
                encoding="utf-8",
            )

            sync_markdown_directory_to_store(
                backend=backend,
                articles_directory=directory,
                store_name=None,
                store_display_name="support-knowledge-base",
                chunking_policy=policy,
                max_workers=1,
            )
            backend.operation_log.clear()

            article_file.write_text(
                "# One\n\nArticle URL: https://example.com/1\n\n---\n\nUpdated body.\n",
                encoding="utf-8",
            )
            update_run = sync_markdown_directory_to_store(
                backend=backend,
                articles_directory=directory,
                store_name=backend.store_name,
                store_display_name="support-knowledge-base",
                chunking_policy=policy,
                max_workers=1,
            )

        self.assertEqual(update_run.updated_count, 1)
        self.assertEqual(update_run.total_store_documents, 1)
        self.assertEqual(
            backend.operation_log,
            [
                ("upload", "article-one"),
                ("delete", "fileSearchStores/test-store/documents/doc-1"),
            ],
        )

    def test_failed_update_preserves_existing_remote_document(self) -> None:
        policy = ChunkingPolicy(max_tokens_per_chunk=20, max_overlap_tokens=4)
        backend = FakeVectorStoreBackend()

        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            article_file = directory / "article-one.md"
            article_file.write_text(
                "# One\n\nArticle URL: https://example.com/1\n\n---\n\nOriginal body.\n",
                encoding="utf-8",
            )
            sync_markdown_directory_to_store(
                backend=backend,
                articles_directory=directory,
                store_name=None,
                store_display_name="support-knowledge-base",
                chunking_policy=policy,
                max_workers=1,
            )
            original_doc_names = set(backend.documents.keys())

            backend.failing_slugs.add("article-one")
            article_file.write_text(
                "# One\n\nArticle URL: https://example.com/1\n\n---\n\nChanged body.\n",
                encoding="utf-8",
            )
            failed_run = sync_markdown_directory_to_store(
                backend=backend,
                articles_directory=directory,
                store_name=backend.store_name,
                store_display_name="support-knowledge-base",
                chunking_policy=policy,
                max_workers=1,
            )

        self.assertEqual(failed_run.failed_count, 1)
        self.assertEqual(set(backend.documents.keys()), original_doc_names)

    def test_deduplicates_when_store_contains_multiple_documents_for_same_slug(self) -> None:
        policy = ChunkingPolicy(max_tokens_per_chunk=20, max_overlap_tokens=4)
        backend = FakeVectorStoreBackend()

        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            article_file = directory / "article-one.md"
            article_file.write_text(
                "# One\n\nArticle URL: https://example.com/1\n\n---\n\nBody.\n",
                encoding="utf-8",
            )
            local_article = load_markdown_article(article_file, policy)
            backend.documents["fileSearchStores/test-store/documents/dup-1"] = RemoteDocument(
                name="fileSearchStores/test-store/documents/dup-1",
                slug="article-one",
                content_hash=local_article.content_hash,
                estimated_chunks=1,
            )
            backend.documents["fileSearchStores/test-store/documents/dup-2"] = RemoteDocument(
                name="fileSearchStores/test-store/documents/dup-2",
                slug="article-one",
                content_hash=local_article.content_hash,
                estimated_chunks=1,
            )

            summary = sync_markdown_directory_to_store(
                backend=backend,
                articles_directory=directory,
                store_name=backend.store_name,
                store_display_name="support-knowledge-base",
                chunking_policy=policy,
                max_workers=1,
            )

        self.assertEqual(summary.updated_count, 1)
        self.assertEqual(summary.total_store_documents, 1)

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

        expected_store = types.FileSearchStore(
            name="fileSearchStores/s1",
            display_name="support-knowledge-base",
        )
        mock_client.file_search_stores.get.side_effect = [
            build_api_error(429, "Rate limit exceeded"),
            expected_store,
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

    def test_extracts_answer_text_and_deduplicates_file_citations(self) -> None:
        youtube_url = "https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube-with-OptiSigns"
        first_chunk_citation = SimpleNamespace(
            type="file_citation",
            source="Chunk 1 snippet",
            file_name="fileSearchStores/s1/documents/d1",
            custom_metadata={"article_url": youtube_url},
        )
        second_chunk_citation = SimpleNamespace(
            type="file_citation",
            source="Chunk 2 snippet",
            file_name="fileSearchStores/s1/documents/d1",
            custom_metadata={"article_url": youtube_url},
        )
        interaction = SimpleNamespace(
            id="int-123",
            output_text="fallback",
            steps=[
                SimpleNamespace(type="file_search_call", content=[]),
                SimpleNamespace(
                    type="model_output",
                    content=[
                        SimpleNamespace(
                            type="text",
                            text="- Open Files/Assets -> Apps -> YouTube.",
                            annotations=[first_chunk_citation, second_chunk_citation],
                        )
                    ],
                ),
            ],
        )

        reply = extract_assistant_reply(interaction)

        self.assertEqual(reply.interaction_id, "int-123")
        self.assertEqual(reply.answer_text, "- Open Files/Assets -> Apps -> YouTube.")
        self.assertEqual(
            reply.citations,
            (
                Citation(
                    source="Chunk 1 snippet",
                    file_name="fileSearchStores/s1/documents/d1",
                    article_url=youtube_url,
                ),
            ),
        )


if __name__ == "__main__":
    unittest.main()
