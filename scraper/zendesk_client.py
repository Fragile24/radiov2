from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum
from itertools import islice
from types import TracebackType

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from scraper.models import Article, build_article_slug


DEFAULT_BASE_URL = "https://support.optisigns.com"
DEFAULT_LOCALE = "en-us"
DEFAULT_PER_PAGE = 100
DEFAULT_TIMEOUT_SECONDS = 30
RETRYABLE_STATUS_CODES = (429, 500, 502, 503, 504)
USER_AGENT = "OptiSignsKnowledgeScraper/1.0"


class PaginationState(Enum):
    FETCHING = "fetching"
    EXHAUSTED = "exhausted"


@dataclass(frozen=True)
class PageCursor:
    state: PaginationState
    next_url: str | None

    @classmethod
    def from_url(cls, url: str | None) -> PageCursor:
        if url:
            return cls(state=PaginationState.FETCHING, next_url=url)
        return cls(state=PaginationState.EXHAUSTED, next_url=None)


class ZendeskClient:
    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        locale: str = DEFAULT_LOCALE,
        per_page: int = DEFAULT_PER_PAGE,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.locale = locale
        self.per_page = per_page
        self.timeout_seconds = timeout_seconds
        self.session = self._create_session()

    def __enter__(self) -> ZendeskClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self.session.close()

    def iter_published_articles(self, limit: int | None = None) -> Iterator[Article]:
        published_articles = (
            article
            for payload in self._iter_pages()
            for raw_article in payload.get("articles", [])
            if (article := self._parse_article(raw_article)) is not None
        )
        if limit is None:
            return published_articles
        return islice(published_articles, limit)

    def fetch_published_articles(self, limit: int | None = None) -> list[Article]:
        return list(self.iter_published_articles(limit=limit))

    def _iter_pages(self) -> Iterator[dict]:
        initial_url = (
            f"{self.base_url}/api/v2/help_center/{self.locale}/articles.json"
            f"?per_page={self.per_page}"
        )
        cursor = PageCursor.from_url(initial_url)

        while cursor.state is PaginationState.FETCHING and cursor.next_url is not None:
            payload = self._fetch_json(cursor.next_url)
            yield payload
            cursor = PageCursor.from_url(payload.get("next_page"))

    def _create_session(self) -> requests.Session:
        session = requests.Session()
        session.headers.update(
            {
                "Accept": "application/json",
                "User-Agent": USER_AGENT,
            }
        )
        retry_policy = Retry(
            total=4,
            backoff_factor=0.5,
            status_forcelist=RETRYABLE_STATUS_CODES,
            allowed_methods=("GET",),
        )
        adapter = HTTPAdapter(max_retries=retry_policy)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        return session

    def _fetch_json(self, url: str) -> dict:
        response = self.session.get(url, timeout=self.timeout_seconds)
        response.raise_for_status()
        return response.json()

    def _parse_article(self, raw_article: dict) -> Article | None:
        if raw_article.get("draft"):
            return None
        body_html = (raw_article.get("body") or "").strip()
        if not body_html:
            return None
        article_id = int(raw_article["id"])
        title = (raw_article.get("title") or "").strip()
        html_url = (raw_article.get("html_url") or "").strip()
        updated_at = (raw_article.get("updated_at") or "").strip()
        slug = build_article_slug(html_url=html_url, article_id=article_id, title=title)
        return Article(
            article_id=article_id,
            title=title,
            slug=slug,
            html_url=html_url,
            updated_at=updated_at,
            body_html=body_html,
        )
