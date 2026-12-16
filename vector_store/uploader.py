from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from enum import Enum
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


class SyncState(Enum):
    SKIPPED = "skipped"
    PENDING_ADD = "pending_add"
    PENDING_UPDATE = "pending_update"
    ADDED = "added"
    UPDATED = "updated"
    FAILED = "failed"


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
class ArticleSyncPlan:
    article: LocalMarkdownArticle
    state: SyncState
    stale_documents: tuple[RemoteDocument, ...]


@dataclass(frozen=True)
class ArticleSyncOutcome:
    state: SyncState
    slug: str
    chunks: int
    error_message: str | None = None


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


def plan_article_sync(
    article: LocalMarkdownArticle,
    remote_docs: list[RemoteDocument],
) -> ArticleSyncPlan:
    if not remote_docs:
        return ArticleSyncPlan(
            article=article,
            state=SyncState.PENDING_ADD,
            stale_documents=(),
        )
    if len(remote_docs) == 1 and remote_docs[0].content_hash == article.content_hash:
        return ArticleSyncPlan(
            article=article,
            state=SyncState.SKIPPED,
            stale_documents=(),
        )
    return ArticleSyncPlan(
        article=article,
        state=SyncState.PENDING_UPDATE,
        stale_documents=tuple(remote_docs),
    )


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

    outcomes: list[ArticleSyncOutcome] = []
    pending_plans: list[ArticleSyncPlan] = []

    for article in articles:
        remote_docs = existing_by_slug.get(article.slug, [])
        plan = plan_article_sync(article, remote_docs)
        if plan.state is SyncState.SKIPPED:
            kept_chunks = remote_docs[0].estimated_chunks or article.estimated_chunks
            outcomes.append(
                ArticleSyncOutcome(
                    state=SyncState.SKIPPED,
                    slug=article.slug,
                    chunks=kept_chunks,
                )
            )
        else:
            pending_plans.append(plan)

    outcomes.extend(
        execute_sync_plans(
            backend=backend,
            store_name=store.name,
            plans=pending_plans,
            chunking_policy=chunking_policy,
            max_workers=max_workers,
        )
    )

    final_snapshot = backend.get_store_snapshot(store.name)
    return summarize_sync_outcomes(
        store=final_snapshot,
        total_local_files=len(articles),
        outcomes=outcomes,
    )


def execute_sync_plans(
    backend: VectorStoreBackend,
    store_name: str,
    plans: list[ArticleSyncPlan],
    chunking_policy: ChunkingPolicy,
    max_workers: int,
) -> list[ArticleSyncOutcome]:
    if not plans:
        return []

    worker_count = max(1, min(max_workers, len(plans)))
    outcomes: list[ArticleSyncOutcome] = []

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [
            executor.submit(
                transition_article_sync,
                backend,
                store_name,
                plan,
                chunking_policy,
            )
            for plan in plans
        ]
        total = len(futures)
        for completed, future in enumerate(as_completed(futures), start=1):
            outcomes.append(future.result())
            if completed % 25 == 0 or completed == total:
                logger.info("Upload progress: %d/%d processed", completed, total)

    return outcomes


def transition_article_sync(
    backend: VectorStoreBackend,
    store_name: str,
    plan: ArticleSyncPlan,
    chunking_policy: ChunkingPolicy,
) -> ArticleSyncOutcome:
    match plan.state:
        case SyncState.SKIPPED:
            return ArticleSyncOutcome(
                state=SyncState.SKIPPED,
                slug=plan.article.slug,
                chunks=plan.article.estimated_chunks,
            )
        case SyncState.PENDING_ADD:
            target_state = SyncState.ADDED
        case SyncState.PENDING_UPDATE:
            target_state = SyncState.UPDATED
        case _:
            raise ValueError(f"Unsupported initial sync state: {plan.state}")

    try:
        backend.upload_article(
            store_name=store_name,
            article=plan.article,
            chunking_policy=chunking_policy,
        )
        for stale_doc in plan.stale_documents:
            backend.delete_document(stale_doc.name)
        return ArticleSyncOutcome(
            state=target_state,
            slug=plan.article.slug,
            chunks=plan.article.estimated_chunks,
        )
    except Exception as exc:
        return ArticleSyncOutcome(
            state=SyncState.FAILED,
            slug=plan.article.slug,
            chunks=0,
            error_message=str(exc),
        )


def summarize_sync_outcomes(
    store: StoreSnapshot,
    total_local_files: int,
    outcomes: list[ArticleSyncOutcome],
) -> SyncSummary:
    added_count = 0
    updated_count = 0
    skipped_count = 0
    failed_count = 0
    embedded_chunks_count = 0
    total_store_chunks = 0

    for outcome in outcomes:
        match outcome.state:
            case SyncState.ADDED:
                added_count += 1
                embedded_chunks_count += outcome.chunks
                total_store_chunks += outcome.chunks
            case SyncState.UPDATED:
                updated_count += 1
                embedded_chunks_count += outcome.chunks
                total_store_chunks += outcome.chunks
            case SyncState.SKIPPED:
                skipped_count += 1
                total_store_chunks += outcome.chunks
            case SyncState.FAILED:
                failed_count += 1
                logger.error("Failed to upload %s: %s", outcome.slug, outcome.error_message)
            case _:
                raise ValueError(f"Unexpected terminal sync state: {outcome.state}")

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
        store.active_documents_count,
        total_store_chunks,
    )

    return SyncSummary(
        store_name=store.name,
        store_display_name=store.display_name,
        total_local_files=total_local_files,
        added_count=added_count,
        updated_count=updated_count,
        skipped_count=skipped_count,
        failed_count=failed_count,
        embedded_files_count=embedded_files_count,
        embedded_chunks_count=embedded_chunks_count,
        total_store_documents=store.active_documents_count,
        total_store_chunks=total_store_chunks,
    )
