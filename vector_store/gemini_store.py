from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
import time
from typing import Callable, TypeVar

from google import genai
from google.genai import errors, types

from vector_store.chunking import ChunkingPolicy, LocalMarkdownArticle


logger = logging.getLogger(__name__)

MARKDOWN_MIME_TYPE = "text/markdown"
DEFAULT_POLL_INTERVAL_SECONDS = 1.5
DEFAULT_OPERATION_TIMEOUT_SECONDS = 180.0
DEFAULT_MAX_RETRIES = 4
DEFAULT_RETRY_BASE_SECONDS = 2.0
RETRYABLE_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
MAX_DISPLAY_NAME_LENGTH = 256

ResultT = TypeVar("ResultT")


class OperationState(Enum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    TIMED_OUT = "timed_out"


class RetryAction(Enum):
    RETRY = "retry"
    ABORT = "abort"


@dataclass(frozen=True)
class RemoteDocument:
    name: str
    slug: str
    content_hash: str
    estimated_chunks: int


@dataclass(frozen=True)
class StoreSnapshot:
    name: str
    display_name: str
    active_documents_count: int
    failed_documents_count: int
    size_bytes: int


class GeminiFileSearchStore:
    def __init__(
        self,
        api_key: str,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        operation_timeout_seconds: float = DEFAULT_OPERATION_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> None:
        self.client = genai.Client(api_key=api_key)
        self.poll_interval_seconds = poll_interval_seconds
        self.operation_timeout_seconds = operation_timeout_seconds
        self.max_retries = max_retries

    def resolve_or_create_store(
        self,
        store_name: str | None,
        display_name: str,
    ) -> StoreSnapshot:
        if store_name:
            store = self._with_retry(
                lambda: self.client.file_search_stores.get(name=store_name)
            )
            return self._to_snapshot(store)

        existing = self._find_store_by_display_name(display_name)
        if existing is not None:
            return self._to_snapshot(existing)

        created = self._with_retry(
            lambda: self.client.file_search_stores.create(
                config=types.CreateFileSearchStoreConfig(display_name=display_name)
            )
        )
        return self._to_snapshot(created)

    def get_store_snapshot(self, store_name: str) -> StoreSnapshot:
        store = self._with_retry(
            lambda: self.client.file_search_stores.get(name=store_name)
        )
        return self._to_snapshot(store)

    def list_documents_by_slug(self, store_name: str) -> dict[str, list[RemoteDocument]]:
        documents_by_slug: dict[str, list[RemoteDocument]] = {}
        documents = self._with_retry(
            lambda: list(self.client.file_search_stores.documents.list(parent=store_name))
        )
        for document in documents:
            remote = self._parse_remote_document(document)
            if remote is None:
                continue
            documents_by_slug.setdefault(remote.slug, []).append(remote)
        return documents_by_slug

    def upload_article(
        self,
        store_name: str,
        article: LocalMarkdownArticle,
        chunking_policy: ChunkingPolicy,
    ) -> str:
        upload_config = types.UploadToFileSearchStoreConfig(
            display_name=build_document_display_name(article),
            mime_type=MARKDOWN_MIME_TYPE,
            custom_metadata=build_document_metadata(article),
            chunking_config=types.ChunkingConfig(
                white_space_config=types.WhiteSpaceConfig(
                    max_tokens_per_chunk=chunking_policy.max_tokens_per_chunk,
                    max_overlap_tokens=chunking_policy.max_overlap_tokens,
                )
            ),
        )
        operation = self._with_retry(
            lambda: self.client.file_search_stores.upload_to_file_search_store(
                file_search_store_name=store_name,
                file=article.path,
                config=upload_config,
            )
        )
        completed_operation = self._poll_operation(operation, article.slug)
        if completed_operation.response and completed_operation.response.document_name:
            return completed_operation.response.document_name
        return ""

    def delete_document(self, document_name: str) -> None:
        self._with_retry(
            lambda: self.client.file_search_stores.documents.delete(
                name=document_name,
                config=types.DeleteDocumentConfig(force=True),
            )
        )

    def _find_store_by_display_name(
        self,
        display_name: str,
    ) -> types.FileSearchStore | None:
        stores = self._with_retry(lambda: list(self.client.file_search_stores.list()))
        for store in stores:
            if (store.display_name or "").strip() == display_name:
                return store
        return None

    def _poll_operation(
        self,
        operation: types.UploadToFileSearchStoreOperation,
        article_slug: str,
    ) -> types.UploadToFileSearchStoreOperation:
        deadline = time.monotonic() + self.operation_timeout_seconds
        current = operation

        while True:
            state = classify_operation_state(current, time.monotonic(), deadline)
            match state:
                case OperationState.SUCCEEDED:
                    return current
                case OperationState.FAILED:
                    raise RuntimeError(
                        f"Upload operation failed for {article_slug}: {current.error}"
                    )
                case OperationState.TIMED_OUT:
                    raise TimeoutError(
                        f"Timed out waiting for operation {current.name}"
                    )
                case OperationState.RUNNING:
                    time.sleep(self.poll_interval_seconds)
                    current = self._with_retry(lambda: self.client.operations.get(current))

    def _with_retry(self, operation: Callable[[], ResultT]) -> ResultT:
        attempt = 0
        while True:
            try:
                return operation()
            except errors.APIError as exc:
                action = decide_retry_action(exc, attempt, self.max_retries)
                match action:
                    case RetryAction.ABORT:
                        raise
                    case RetryAction.RETRY:
                        delay = DEFAULT_RETRY_BASE_SECONDS * (2**attempt)
                        logger.warning(
                            "Transient Gemini API error (code=%s), retrying in %.1fs",
                            exc.code,
                            delay,
                        )
                        time.sleep(delay)
                        attempt += 1

    def _parse_remote_document(
        self,
        document: types.Document,
    ) -> RemoteDocument | None:
        if not document.name:
            return None
        metadata = extract_metadata_map(document.custom_metadata or [])
        slug = metadata.get("slug") or ""
        if not slug:
            return None
        content_hash = metadata.get("content_hash") or ""
        raw_chunks = metadata.get("estimated_chunks")
        estimated_chunks = int(float(raw_chunks)) if raw_chunks else 0
        return RemoteDocument(
            name=document.name,
            slug=slug,
            content_hash=content_hash,
            estimated_chunks=estimated_chunks,
        )

    def _to_snapshot(self, store: types.FileSearchStore) -> StoreSnapshot:
        return StoreSnapshot(
            name=store.name or "",
            display_name=store.display_name or "",
            active_documents_count=int(store.active_documents_count or 0),
            failed_documents_count=int(store.failed_documents_count or 0),
            size_bytes=int(store.size_bytes or 0),
        )


def classify_operation_state(
    operation: types.UploadToFileSearchStoreOperation,
    now_monotonic: float,
    deadline_monotonic: float,
) -> OperationState:
    if operation.done:
        if operation.error:
            return OperationState.FAILED
        return OperationState.SUCCEEDED
    if now_monotonic >= deadline_monotonic:
        return OperationState.TIMED_OUT
    return OperationState.RUNNING


def decide_retry_action(
    exc: errors.APIError,
    attempt: int,
    max_retries: int,
) -> RetryAction:
    if exc.code in RETRYABLE_HTTP_CODES and attempt < max_retries:
        return RetryAction.RETRY
    return RetryAction.ABORT


def build_document_display_name(article: LocalMarkdownArticle) -> str:
    if article.article_url:
        candidate = f"{article.title} | Article URL: {article.article_url}"
    else:
        candidate = article.title
    return candidate[:MAX_DISPLAY_NAME_LENGTH]


def build_document_metadata(
    article: LocalMarkdownArticle,
) -> list[types.CustomMetadata]:
    metadata = [
        types.CustomMetadata(key="slug", string_value=article.slug),
        types.CustomMetadata(key="content_hash", string_value=article.content_hash),
        types.CustomMetadata(
            key="estimated_chunks",
            numeric_value=float(article.estimated_chunks),
        ),
    ]
    if article.article_url:
        metadata.append(
            types.CustomMetadata(key="article_url", string_value=article.article_url)
        )
    if article.last_updated:
        metadata.append(
            types.CustomMetadata(key="last_updated", string_value=article.last_updated)
        )
    return metadata


def extract_metadata_map(
    custom_metadata: list[types.CustomMetadata],
) -> dict[str, str]:
    extracted: dict[str, str] = {}
    for entry in custom_metadata:
        if not entry.key:
            continue
        if entry.string_value is not None:
            extracted[entry.key] = entry.string_value
        elif entry.numeric_value is not None:
            extracted[entry.key] = str(entry.numeric_value)
    return extracted
