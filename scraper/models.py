from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from urllib.parse import urlparse


NON_SLUG_CHARACTERS = re.compile(r"[^a-z0-9-]+")
MULTIPLE_HYPHENS = re.compile(r"-{2,}")
MAX_SLUG_LENGTH = 120


@dataclass(frozen=True)
class Article:
    article_id: int
    title: str
    slug: str
    html_url: str
    updated_at: str
    body_html: str


@dataclass(frozen=True)
class ScrapeSummary:
    fetched_count: int
    saved_count: int
    skipped_count: int
    output_directory: Path


def sanitize_slug(raw_text: str) -> str:
    lowercased = raw_text.strip().lower()
    replaced = NON_SLUG_CHARACTERS.sub("-", lowercased)
    collapsed = MULTIPLE_HYPHENS.sub("-", replaced).strip("-")
    return collapsed[:MAX_SLUG_LENGTH].rstrip("-")


def build_article_slug(html_url: str, article_id: int, title: str) -> str:
    url_path = urlparse(html_url).path.rstrip("/")
    url_segment = url_path.split("/")[-1] if url_path else ""
    slug_from_url = sanitize_slug(url_segment)
    if slug_from_url:
        return slug_from_url
    slug_from_title = sanitize_slug(title)
    if slug_from_title:
        return f"{article_id}-{slug_from_title}"
    return f"article-{article_id}"


def render_article_document(article: Article, markdown_body: str) -> str:
    clean_title = " ".join(article.title.split())
    header_lines = [
        f"# {clean_title}",
        "",
        f"Article URL: {article.html_url}",
    ]
    if article.updated_at:
        header_lines.append(f"Last Updated: {article.updated_at}")
    header = "\n".join(header_lines)
    body = markdown_body.strip()
    return f"{header}\n\n---\n\n{body}\n"
