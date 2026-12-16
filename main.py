from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import tempfile

from dotenv import load_dotenv

from scraper.models import ScrapeSummary
from scraper.pipeline import run_scrape_pipeline
from scraper.zendesk_client import DEFAULT_BASE_URL, DEFAULT_LOCALE
from upload_vector_store import DEFAULT_STORE_DISPLAY_NAME, resolve_api_key
from vector_store.chunking import (
    DEFAULT_MAX_OVERLAP_TOKENS,
    DEFAULT_MAX_TOKENS_PER_CHUNK,
    ChunkingPolicy,
)
from vector_store.gemini_store import GeminiFileSearchStore
from vector_store.uploader import (
    DEFAULT_MAX_WORKERS,
    SyncSummary,
    VectorStoreBackend,
    sync_markdown_directory_to_store,
)


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DailyRunReport:
    run_at_utc: str
    store_name: str
    store_display_name: str
    fetched: int
    scraped_saved: int
    scraped_skipped: int
    added: int
    updated: int
    skipped: int
    failed: int
    embedded_files: int
    embedded_chunks: int
    total_store_documents: int
    total_store_chunks: int


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run daily help center scrape and Gemini File Search delta sync."
    )
    parser.add_argument(
        "--articles-dir",
        type=Path,
        default=None,
        help="Optional directory for scraped Markdown files. Uses a clean temporary directory when omitted.",
    )
    parser.add_argument(
        "--store-name",
        default=os.getenv("GEMINI_STORE_NAME") or None,
        help="Existing Gemini File Search Store resource name.",
    )
    parser.add_argument(
        "--store-display-name",
        default=os.getenv("GEMINI_STORE_DISPLAY_NAME", DEFAULT_STORE_DISPLAY_NAME),
        help="Display name used when finding or creating the store.",
    )
    parser.add_argument(
        "--locale",
        default=DEFAULT_LOCALE,
        help="Zendesk Help Center locale segment.",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="Zendesk Help Center base URL.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=parse_optional_int(os.getenv("SCRAPE_LIMIT")),
        help="Optional limit on number of articles to scrape and sync.",
    )
    parser.add_argument(
        "--max-tokens-per-chunk",
        type=int,
        default=DEFAULT_MAX_TOKENS_PER_CHUNK,
        help="Maximum whitespace tokens per chunk.",
    )
    parser.add_argument(
        "--max-overlap-tokens",
        type=int,
        default=DEFAULT_MAX_OVERLAP_TOKENS,
        help="Overlapping tokens between consecutive chunks.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help="Number of concurrent upload workers.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=None,
        help="Optional JSON file path to save the run report artifact.",
    )
    return parser.parse_args()


def parse_optional_int(raw_value: str | None) -> int | None:
    if raw_value is None or not raw_value.strip():
        return None
    return int(raw_value.strip())


def build_daily_run_report(
    scrape_summary: ScrapeSummary,
    sync_summary: SyncSummary,
) -> DailyRunReport:
    return DailyRunReport(
        run_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        store_name=sync_summary.store_name,
        store_display_name=sync_summary.store_display_name,
        fetched=scrape_summary.fetched_count,
        scraped_saved=scrape_summary.saved_count,
        scraped_skipped=scrape_summary.skipped_count,
        added=sync_summary.added_count,
        updated=sync_summary.updated_count,
        skipped=sync_summary.skipped_count,
        failed=sync_summary.failed_count,
        embedded_files=sync_summary.embedded_files_count,
        embedded_chunks=sync_summary.embedded_chunks_count,
        total_store_documents=sync_summary.total_store_documents,
        total_store_chunks=sync_summary.total_store_chunks,
    )


def write_report_artifact(report: DailyRunReport, report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(asdict(report), indent=2) + "\n",
        encoding="utf-8",
    )


def execute_daily_sync(
    backend: VectorStoreBackend,
    articles_directory: Path,
    store_name: str | None,
    store_display_name: str,
    chunking_policy: ChunkingPolicy,
    limit: int | None = None,
    base_url: str = DEFAULT_BASE_URL,
    locale: str = DEFAULT_LOCALE,
    max_workers: int = DEFAULT_MAX_WORKERS,
    report_path: Path | None = None,
) -> DailyRunReport:
    scrape_summary = run_scrape_pipeline(
        output_directory=articles_directory,
        limit=limit,
        base_url=base_url,
        locale=locale,
    )
    sync_summary = sync_markdown_directory_to_store(
        backend=backend,
        articles_directory=articles_directory,
        store_name=store_name,
        store_display_name=store_display_name,
        chunking_policy=chunking_policy,
        limit=limit,
        max_workers=max_workers,
    )
    report = build_daily_run_report(scrape_summary, sync_summary)
    if report_path is not None:
        write_report_artifact(report, report_path)
    logger.info(
        "Daily job summary: added=%d updated=%d skipped=%d failed=%d store=%s",
        report.added,
        report.updated,
        report.skipped,
        report.failed,
        report.store_name,
    )
    return report


def main() -> int:
    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    arguments = parse_arguments()
    api_key = resolve_api_key()
    policy = ChunkingPolicy(
        max_tokens_per_chunk=arguments.max_tokens_per_chunk,
        max_overlap_tokens=arguments.max_overlap_tokens,
    )
    backend = GeminiFileSearchStore(api_key=api_key)

    if arguments.articles_dir is not None:
        report = execute_daily_sync(
            backend=backend,
            articles_directory=arguments.articles_dir,
            store_name=arguments.store_name,
            store_display_name=arguments.store_display_name,
            chunking_policy=policy,
            limit=arguments.limit,
            base_url=arguments.base_url,
            locale=arguments.locale,
            max_workers=arguments.workers,
            report_path=arguments.report_path,
        )
    else:
        with tempfile.TemporaryDirectory() as temporary_directory:
            report = execute_daily_sync(
                backend=backend,
                articles_directory=Path(temporary_directory),
                store_name=arguments.store_name,
                store_display_name=arguments.store_display_name,
                chunking_policy=policy,
                limit=arguments.limit,
                base_url=arguments.base_url,
                locale=arguments.locale,
                max_workers=arguments.workers,
                report_path=arguments.report_path,
            )

    return 1 if report.failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
