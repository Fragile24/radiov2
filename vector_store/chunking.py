from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re


DEFAULT_MAX_TOKENS_PER_CHUNK = 400
DEFAULT_MAX_OVERLAP_TOKENS = 80
GEMINI_MAX_TOKENS_PER_CHUNK = 512
ARTICLE_URL_PATTERN = re.compile(r"^Article URL:\s*(.+)$", re.MULTILINE)
LAST_UPDATED_PATTERN = re.compile(r"^Last Updated:\s*(.+)$", re.MULTILINE)
HEADING_TITLE_PATTERN = re.compile(r"^#\s+(.+)$", re.MULTILINE)


@dataclass(frozen=True)
class ChunkingPolicy:
    max_tokens_per_chunk: int = DEFAULT_MAX_TOKENS_PER_CHUNK
    max_overlap_tokens: int = DEFAULT_MAX_OVERLAP_TOKENS

    def __post_init__(self) -> None:
        if self.max_tokens_per_chunk <= 0:
            raise ValueError("max_tokens_per_chunk must be positive")
        if self.max_tokens_per_chunk > GEMINI_MAX_TOKENS_PER_CHUNK:
            raise ValueError(
                f"max_tokens_per_chunk cannot exceed {GEMINI_MAX_TOKENS_PER_CHUNK}"
            )
        if self.max_overlap_tokens < 0:
            raise ValueError("max_overlap_tokens cannot be negative")
        if self.max_overlap_tokens >= self.max_tokens_per_chunk:
            raise ValueError("max_overlap_tokens must be smaller than max_tokens_per_chunk")

    def to_gemini_config(self) -> dict:
        return {
            "white_space_config": {
                "max_tokens_per_chunk": self.max_tokens_per_chunk,
                "max_overlap_tokens": self.max_overlap_tokens,
            }
        }


@dataclass(frozen=True)
class LocalMarkdownArticle:
    path: Path
    slug: str
    title: str
    article_url: str
    last_updated: str
    content_hash: str
    estimated_chunks: int


def estimate_chunk_count(text: str, policy: ChunkingPolicy) -> int:
    token_count = len(text.split())
    if token_count == 0:
        return 0
    if token_count <= policy.max_tokens_per_chunk:
        return 1
    stride = policy.max_tokens_per_chunk - policy.max_overlap_tokens
    remaining_tokens = token_count - policy.max_tokens_per_chunk
    return 1 + math.ceil(remaining_tokens / stride)


def compute_content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def load_markdown_article(file_path: Path, policy: ChunkingPolicy) -> LocalMarkdownArticle:
    content = file_path.read_text(encoding="utf-8")
    title_match = HEADING_TITLE_PATTERN.search(content)
    url_match = ARTICLE_URL_PATTERN.search(content)
    updated_match = LAST_UPDATED_PATTERN.search(content)

    slug = file_path.stem
    title = title_match.group(1).strip() if title_match else slug
    article_url = url_match.group(1).strip() if url_match else ""
    last_updated = updated_match.group(1).strip() if updated_match else ""

    return LocalMarkdownArticle(
        path=file_path,
        slug=slug,
        title=title,
        article_url=article_url,
        last_updated=last_updated,
        content_hash=compute_content_hash(content),
        estimated_chunks=estimate_chunk_count(content, policy),
    )


def discover_markdown_articles(
    articles_directory: Path,
    policy: ChunkingPolicy,
    limit: int | None = None,
) -> list[LocalMarkdownArticle]:
    markdown_paths = sorted(articles_directory.glob("*.md"))
    if limit is not None:
        markdown_paths = markdown_paths[:limit]
    return [load_markdown_article(path, policy) for path in markdown_paths]
