from __future__ import annotations

import logging
from pathlib import Path

from scraper.markdown_converter import convert_html_to_markdown
from scraper.models import Article, ScrapeSummary, render_article_document
from scraper.zendesk_client import DEFAULT_BASE_URL, DEFAULT_LOCALE, ZendeskClient


logger = logging.getLogger(__name__)


def run_scrape_pipeline(
    output_directory: Path,
    limit: int | None = None,
    base_url: str = DEFAULT_BASE_URL,
    locale: str = DEFAULT_LOCALE,
) -> ScrapeSummary:
    output_directory.mkdir(parents=True, exist_ok=True)
    fetched_count = 0
    saved_count = 0
    skipped_count = 0

    with ZendeskClient(base_url=base_url, locale=locale) as client:
        for article in client.iter_published_articles(limit=limit):
            fetched_count += 1
            saved_path = save_article_as_markdown(article, output_directory)
            if saved_path is None:
                skipped_count += 1
                logger.warning("Skipped empty article %s (%s)", article.article_id, article.title)
                continue
            saved_count += 1

    logger.info(
        "Scraped %d articles: saved=%d skipped=%d output=%s",
        fetched_count,
        saved_count,
        skipped_count,
        output_directory,
    )
    return ScrapeSummary(
        fetched_count=fetched_count,
        saved_count=saved_count,
        skipped_count=skipped_count,
        output_directory=output_directory,
    )


def save_article_as_markdown(article: Article, output_directory: Path) -> Path | None:
    markdown_body = convert_html_to_markdown(article.body_html)
    if not markdown_body.strip():
        return None
    document = render_article_document(article, markdown_body)
    target_path = output_directory / f"{article.slug}.md"
    target_path.write_text(document, encoding="utf-8")
    return target_path
