from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from vector_store.chunking import (
    ChunkingPolicy,
    LocalMarkdownArticle,
    estimate_chunk_count,
    load_markdown_article,
)
from vector_store.gemini_store import (
    RemoteDocument,
    StoreSnapshot,
    build_document_display_name,
    build_document_metadata,
    extract_metadata_map,
)
from vector_store.uploader import sync_markdown_directory_to_store


class FakeVectorStoreBackend:
    def __init__(self, failing_slugs: set[str] | None = None) -> None:
        self.store_name = "fileSearchStores/test-store"
        self.display_name = "support-knowledge-base"
        self.documents: dict[str, RemoteDocument] = {}
        self.counter = 0
        self.failing_slugs = failing_slugs or set()
        self.deleted_names: list[str] = []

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
        self.deleted_names.append(document_name)
        self.documents.pop(document_name, None)


class VectorStoreTests(unittest.TestCase):
    def test_chunking_policy_validation_and_gemini_config(self) -> None:
        policy = ChunkingPolicy(max_tokens_per_chunk=400, max_overlap_tokens=80)

        self.assertEqual(
            policy.to_gemini_config(),
            {
                "white_space_config": {
                    "max_tokens_per_chunk": 400,
                    "max_overlap_tokens": 80,
                }
            },
        )
        with self.assertRaises(ValueError):
            ChunkingPolicy(max_tokens_per_chunk=100, max_overlap_tokens=100)

    def test_estimates_chunk_count_with_overlap(self) -> None:
        policy = ChunkingPolicy(max_tokens_per_chunk=10, max_overlap_tokens=2)

        self.assertEqual(estimate_chunk_count("", policy), 0)
        self.assertEqual(estimate_chunk_count("one two three", policy), 1)
        self.assertEqual(estimate_chunk_count(" ".join(["word"] * 10), policy), 1)
        self.assertEqual(estimate_chunk_count(" ".join(["word"] * 11), policy), 2)
        self.assertEqual(estimate_chunk_count(" ".join(["word"] * 19), policy), 3)

    def test_loads_article_metadata_and_builds_gemini_fields(self) -> None:
        policy = ChunkingPolicy(max_tokens_per_chunk=50, max_overlap_tokens=10)
        with tempfile.TemporaryDirectory() as temp_dir:
            article_path = Path(temp_dir) / "360051014713-how-to-use-youtube.md"
            article_path.write_text(
                "# How to Use YouTube with OptiSigns\n\n"
                "Article URL: https://support.optisigns.com/hc/en-us/articles/360051014713\n"
                "Last Updated: 2026-11-25T18:07:32Z\n\n"
                "---\n\n"
                "Paste your YouTube link and click Save.\n",
                encoding="utf-8",
            )

            article = load_markdown_article(article_path, policy)
            display_name = build_document_display_name(article)
            metadata = extract_metadata_map(build_document_metadata(article))

        self.assertEqual(article.slug, "360051014713-how-to-use-youtube")
        self.assertEqual(article.title, "How to Use YouTube with OptiSigns")
        self.assertEqual(
            article.article_url,
            "https://support.optisigns.com/hc/en-us/articles/360051014713",
        )
        self.assertEqual(article.estimated_chunks, 1)
        self.assertIn("Article URL: https://support.optisigns.com", display_name)
        self.assertEqual(metadata["slug"], article.slug)
        self.assertEqual(metadata["content_hash"], article.content_hash)

    def test_sync_handles_add_skip_update_and_failure(self) -> None:
        policy = ChunkingPolicy(max_tokens_per_chunk=20, max_overlap_tokens=4)
        backend = FakeVectorStoreBackend()

        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            first_file = directory / "article-one.md"
            second_file = directory / "article-two.md"
            first_file.write_text("# One\n\nArticle URL: https://example.com/1\n\n---\n\nBody one.\n", encoding="utf-8")
            second_file.write_text("# Two\n\nArticle URL: https://example.com/2\n\n---\n\nBody two.\n", encoding="utf-8")

            first_run = sync_markdown_directory_to_store(
                backend=backend,
                articles_directory=directory,
                store_name=None,
                store_display_name="support-knowledge-base",
                chunking_policy=policy,
                max_workers=2,
            )
            self.assertEqual(first_run.added_count, 2)
            self.assertEqual(first_run.updated_count, 0)
            self.assertEqual(first_run.skipped_count, 0)
            self.assertEqual(first_run.embedded_files_count, 2)
            self.assertEqual(first_run.embedded_chunks_count, 2)
            self.assertEqual(first_run.total_store_documents, 2)

            second_run = sync_markdown_directory_to_store(
                backend=backend,
                articles_directory=directory,
                store_name=first_run.store_name,
                store_display_name="support-knowledge-base",
                chunking_policy=policy,
                max_workers=2,
            )
            self.assertEqual(second_run.added_count, 0)
            self.assertEqual(second_run.updated_count, 0)
            self.assertEqual(second_run.skipped_count, 2)
            self.assertEqual(second_run.embedded_files_count, 0)

            first_file.write_text("# One\n\nArticle URL: https://example.com/1\n\n---\n\nUpdated body content.\n", encoding="utf-8")
            third_run = sync_markdown_directory_to_store(
                backend=backend,
                articles_directory=directory,
                store_name=first_run.store_name,
                store_display_name="support-knowledge-base",
                chunking_policy=policy,
                max_workers=2,
            )
            self.assertEqual(third_run.added_count, 0)
            self.assertEqual(third_run.updated_count, 1)
            self.assertEqual(third_run.skipped_count, 1)
            self.assertEqual(third_run.total_store_documents, 2)
            self.assertEqual(len(backend.deleted_names), 1)

            backend.failing_slugs.add("article-two")
            second_file.write_text("# Two\n\nArticle URL: https://example.com/2\n\n---\n\nChanged body.\n", encoding="utf-8")
            fourth_run = sync_markdown_directory_to_store(
                backend=backend,
                articles_directory=directory,
                store_name=first_run.store_name,
                store_display_name="support-knowledge-base",
                chunking_policy=policy,
                max_workers=1,
            )
            self.assertEqual(fourth_run.failed_count, 1)
            self.assertEqual(fourth_run.total_store_documents, 2)


if __name__ == "__main__":
    unittest.main()
