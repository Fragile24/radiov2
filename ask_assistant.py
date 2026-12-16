from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv

from upload_vector_store import DEFAULT_STORE_DISPLAY_NAME, resolve_api_key
from vector_store.assistant import (
    DEFAULT_ASSISTANT_MODEL,
    AssistantReply,
    GeminiSupportAssistant,
    resolve_existing_store_name,
)


DEFAULT_SANITY_CHECK_QUESTION = "How do I add a YouTube video?"
MAX_PRINTED_CITATIONS = 3


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query the Gemini File Search support assistant."
    )
    parser.add_argument(
        "question",
        nargs="?",
        default=DEFAULT_SANITY_CHECK_QUESTION,
        help="Question to ask the assistant.",
    )
    parser.add_argument(
        "--store-name",
        default=os.getenv("GEMINI_STORE_NAME") or None,
        help="Gemini File Search Store resource name.",
    )
    parser.add_argument(
        "--store-display-name",
        default=os.getenv("GEMINI_STORE_DISPLAY_NAME", DEFAULT_STORE_DISPLAY_NAME),
        help="Display name used to locate the existing store when --store-name is omitted.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("GEMINI_MODEL", DEFAULT_ASSISTANT_MODEL),
        help="Gemini model identifier.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start an interactive multi-turn chat session.",
    )
    return parser.parse_args()


def print_reply(reply: AssistantReply) -> None:
    print(reply.answer_text)
    citation_labels = [
        citation.article_url or citation.source or citation.file_name
        for citation in reply.citations
    ]
    unique_labels = [label for label in citation_labels if label][:MAX_PRINTED_CITATIONS]
    if unique_labels:
        print()
        for label in unique_labels:
            print(f"Article URL: {label}")


def run_interactive_session(assistant: GeminiSupportAssistant) -> int:
    previous_id: str | None = None
    print(f"Connected to {assistant.store_name} ({assistant.model}). Type 'exit' to quit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not question:
            continue
        if question.lower() in ("exit", "quit"):
            return 0
        reply = assistant.ask(question, previous_interaction_id=previous_id)
        previous_id = reply.interaction_id or previous_id
        print("\nOptiBot:")
        print_reply(reply)
        print()


def main() -> int:
    load_dotenv()
    arguments = parse_arguments()
    api_key = resolve_api_key()
    store_name = resolve_existing_store_name(
        api_key=api_key,
        store_name=arguments.store_name,
        store_display_name=arguments.store_display_name,
    )
    assistant = GeminiSupportAssistant(
        api_key=api_key,
        store_name=store_name,
        model=arguments.model,
    )
    if arguments.interactive:
        return run_interactive_session(assistant)

    print(f"Question: {arguments.question}\n")
    reply = assistant.ask(arguments.question)
    print_reply(reply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
