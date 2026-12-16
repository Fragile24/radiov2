from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

from vector_store.chunking import (
    DEFAULT_MAX_OVERLAP_TOKENS,
    DEFAULT_MAX_TOKENS_PER_CHUNK,
    ChunkingPolicy,
)
from vector_store.gemini_store import GeminiFileSearchStore
from vector_store.uploader import DEFAULT_MAX_WORKERS, sync_markdown_directory_to_store


DEFAULT_ARTICLES_DIRECTORY = Path("data/articles")
DEFAULT_STORE_DISPLAY_NAME = "support-knowledge-base"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upload scraped Markdown articles to a Gemini File Search Store."
    )
    parser.add_argument(
        "--articles-dir",
        type=Path,
        default=DEFAULT_ARTICLES_DIRECTORY,
        help="Directory containing scraped Markdown files.",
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
        "--limit",
        type=int,
        default=None,
        help="Optional limit on the number of local Markdown files to upload.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help="Number of concurrent upload workers.",
    )
    return parser.parse_args()


def resolve_api_key() -> str:
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError(
            "Missing GEMINI_API_KEY (or API_KEY) environment variable."
        )
    return api_key


def main() -> int:
    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    arguments = parse_arguments()
    api_key = resolve_api_key()

    if not arguments.articles_dir.exists():
        raise FileNotFoundError(
            f"Articles directory not found: {arguments.articles_dir}"
        )

    policy = ChunkingPolicy(
        max_tokens_per_chunk=arguments.max_tokens_per_chunk,
        max_overlap_tokens=arguments.max_overlap_tokens,
    )
    store_backend = GeminiFileSearchStore(api_key=api_key)
    summary = sync_markdown_directory_to_store(
        backend=store_backend,
        articles_directory=arguments.articles_dir,
        store_name=arguments.store_name,
        store_display_name=arguments.store_display_name,
        chunking_policy=policy,
        limit=arguments.limit,
        max_workers=arguments.workers,
    )
    logging.getLogger(__name__).info(
        "Vector store ready: %s (embedded_files=%d embedded_chunks=%d active_docs=%d)",
        summary.store_name,
        summary.embedded_files_count,
        summary.embedded_chunks_count,
        summary.total_store_documents,
    )
    return 1 if summary.failed_count > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
