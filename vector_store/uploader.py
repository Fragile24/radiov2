from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Protocol

from vector_store.chunking import (
    ChunkingPolicy,
    LocalMarkdownArticle,
    discover_markdown_articles,
)
from vector_store.gemini_store import RemoteDocument, StoreSnapshot


logger = logging.getLogger(__name__)

DEFAULT_MAX_WORKERS = 4


class VectorStoreBackend(Protocol):
    def resolve_or_create_store(
        self,
        store_name: str | None,
        display_name: str,
    ) -> StoreSnapshot: ...

    def get_store_snapshot(self, store_name: str) -> StoreSnapshot: ...

    def list_documents_by_slug(
        self,
        store_name: str,
    ) -> dict[str, list[RemoteDocument]]: ...

    def upload_article(
        self,
        store_name: str,
        article: LocalMarkdownArticle,
        chunking_policy: ChunkingPolicy,
    ) -> str: ...

    def delete_document(self, document_name: str) -> None: ...


@dataclass(frozen=True)
class SyncSummary:
    store_name: str
    store_display_name: str
    total_local_files: int
    added_count: int
    updated_count: int
    skipped_count: int
    failed_count: int
    embedded_files_count: int
    embedded_chunks_count: int
    total_store_documents: int
    total_store_chunks: int


@dataclass(frozen=True)
class ArticleSyncOutcome:
    action: str
    slug: str
    chunks: int
    error_message: str | None = None


def sync_markdown_directory_to_store(
    backend: VectorStoreBackend,
    articles_directory: Path,
    store_name: str | None,
    store_display_name: str,
    chunking_policy: ChunkingPolicy,
    limit: int | None = None,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> SyncSummary:
    articles = discover_markdown_articles(
        articles_directory=articles_directory,
        policy=chunking_policy,
        limit=limit,
    )
    store = backend.resolve_or_create_store(
        store_name=store_name,
        display_name=store_display_name,
    )
    existing_by_slug = backend.list_documents_by_slug(store.name)

    logger.info(
        "Target Gemini File Search Store: name=%s display_name=%s local_files=%d existing_docs=%d chunk_tokens=%d overlap_tokens=%d",
        store.name,
        store.display_name,
        len(articles),
        sum(len(docs) for docs in existing_by_slug.values()),
        chunking_policy.max_tokens_per_chunk,
        chunking_policy.max_overlap_tokens,
    )

    added_count = 0
    updated_count = 0
    skipped_count = 0
    failed_count = 0
    embedded_chunks_count = 0
    total_store_chunks = 0
    work_items: list[tuple[LocalMarkdownArticle, list[RemoteDocument], str]] = []

    for article in articles:
        remote_docs = existing_by_slug.get(article.slug, [])
        if has_matching_single_document(remote_docs, article.content_hash):
            skipped_count += 1
            total_store_chunks += remote_docs[0].estimated_chunks or article.estimated_chunks
            continue
        action = "updated" if remote_docs else "added"
        work_items.append((article, remote_docs, action))

    outcomes = execute_upload_work_items(
        backend=backend,
        store_name=store.name,
        work_items=work_items,
        chunking_policy=chunking_policy,
        max_workers=max_workers,
    )

    for outcome in outcomes:
        if outcome.action == "added":
            added_count += 1
            embedded_chunks_count += outcome.chunks
            total_store_chunks += outcome.chunks
        elif outcome.action == "updated":
            updated_count += 1
            embedded_chunks_count += outcome.chunks
            total_store_chunks += outcome.chunks
        else:
            failed_count += 1
            logger.error("Failed to upload %s: %s", outcome.slug, outcome.error_message)

    final_snapshot = backend.get_store_snapshot(store.name)
    embedded_files_count = added_count + updated_count

    logger.info(
        "Sync complete: store=%s added=%d updated=%d skipped=%d failed=%d embedded_files=%d embedded_chunks=%d active_store_docs=%d total_estimated_chunks=%d",
        store.name,
        added_count,
        updated_count,
        skipped_count,
        failed_count,
        embedded_files_count,
        embedded_chunks_count,
        final_snapshot.active_documents_count,
        total_store_chunks,
    )

    return SyncSummary(
        store_name=store.name,
        store_display_name=store.display_name,
        total_local_files=len(articles),
        added_count=added_count,
        updated_count=updated_count,
        skipped_count=skipped_count,
        failed_count=failed_count,
        embedded_files_count=embedded_files_count,
        embedded_chunks_count=embedded_chunks_count,
        total_store_documents=final_snapshot.active_documents_count,
        total_store_chunks=total_store_chunks,
    )


def has_matching_single_document(
    remote_docs: list[RemoteDocument],
    content_hash: str,
) -> bool:
    return len(remote_docs) == 1 and remote_docs[0].content_hash == content_hash


def execute_upload_work_items(
    backend: VectorStoreBackend,
    store_name: str,
    work_items: list[tuple[LocalMarkdownArticle, list[RemoteDocument], str]],
    chunking_policy: ChunkingPolicy,
    max_workers: int,
) -> list[ArticleSyncOutcome]:
    if not work_items:
        return []

    worker_count = max(1, min(max_workers, len(work_items)))
    outcomes: list[ArticleSyncOutcome] = []

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        future_map = {
            executor.submit(
                sync_single_article,
                backend,
                store_name,
                article,
                remote_docs,
                action,
                chunking_policy,
            ): article.slug
            for article, remote_docs, action in work_items
        }
        completed = 0
        total = len(work_items)
        for future in as_completed(future_map):
            outcome = future.result()
            outcomes.append(outcome)
            completed += 1
            if completed % 25 == 0 or completed == total:
                logger.info("Upload progress: %d/%d processed", completed, total)

    return outcomes


def sync_single_article(
    backend: VectorStoreBackend,
    store_name: str,
    article: LocalMarkdownArticle,
    existing_docs: list[RemoteDocument],
    action: str,
    chunking_policy: ChunkingPolicy,
) -> ArticleSyncOutcome:
    try:
        backend.upload_article(
            store_name=store_name,
            article=article,
            chunking_policy=chunking_policy,
        )
        for remote_doc in existing_docs:
            backend.delete_document(remote_doc.name)
        return ArticleSyncOutcome(
            action=action,
            slug=article.slug,
            chunks=article.estimated_chunks,
        )
    except Exception as exc:
        return ArticleSyncOutcome(
            action="failed",
            slug=article.slug,
            chunks=0,
            error_message=str(exc),
        )
