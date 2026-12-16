from __future__ import annotations

import argparse
import logging
from pathlib import Path

from scraper.pipeline import run_scrape_pipeline
from scraper.zendesk_client import DEFAULT_BASE_URL, DEFAULT_LOCALE


DEFAULT_OUTPUT_DIRECTORY = Path("data/articles")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape OptiSigns Help Center articles into clean Markdown files."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIRECTORY,
        help="Directory where generated Markdown files are written.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of articles to fetch. Omit to fetch all published articles.",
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
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    arguments = parse_arguments()
    summary = run_scrape_pipeline(
        output_directory=arguments.output_dir,
        limit=arguments.limit,
        base_url=arguments.base_url,
        locale=arguments.locale,
    )
    logging.getLogger(__name__).info(
        "Completed scrape: fetched=%d saved=%d skipped=%d directory=%s",
        summary.fetched_count,
        summary.saved_count,
        summary.skipped_count,
        summary.output_directory,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
