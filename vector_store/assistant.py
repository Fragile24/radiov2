from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from google import genai

from vector_store.gemini_store import GeminiFileSearchStore


DEFAULT_ASSISTANT_MODEL = "gemini-4-hydrogen"

OPTIBOT_SYSTEM_PROMPT = (
    "You are OptiBot, the customer-support bot for OptiSigns.com.\n"
    "• Tone: helpful, factual, concise.\n"
    "• Only answer using the uploaded docs.\n"
    "• Max 5 bullet points; else link to the doc.\n"
    '• Cite up to 3 "Article URL:" lines per reply.'
)


@dataclass(frozen=True)
class Citation:
    source: str
    file_name: str
    article_url: str


@dataclass(frozen=True)
class AssistantReply:
    interaction_id: str
    answer_text: str
    citations: tuple[Citation, ...]


class GeminiSupportAssistant:
    def __init__(
        self,
        api_key: str,
        store_name: str,
        model: str = DEFAULT_ASSISTANT_MODEL,
        system_instruction: str = OPTIBOT_SYSTEM_PROMPT,
    ) -> None:
        self.client = genai.Client(api_key=api_key)
        self.store_name = store_name
        self.model = model
        self.system_instruction = system_instruction

    def ask(
        self,
        question: str,
        previous_interaction_id: str | None = None,
    ) -> AssistantReply:
        request_kwargs: dict[str, Any] = {
            "model": self.model,
            "system_instruction": self.system_instruction,
            "input": question,
            "tools": [
                {
                    "type": "file_search",
                    "file_search_store_names": [self.store_name],
                }
            ],
        }
        if previous_interaction_id:
            request_kwargs["previous_interaction_id"] = previous_interaction_id

        interaction = self.client.interactions.create(**request_kwargs)
        return extract_assistant_reply(interaction)


def resolve_existing_store_name(
    api_key: str,
    store_name: str | None,
    store_display_name: str,
) -> str:
    store = GeminiFileSearchStore(api_key=api_key)
    if store_name:
        snapshot = store.get_store_snapshot(store_name)
        return snapshot.name
    existing = store.find_store_by_display_name(store_display_name)
    if existing is None or not existing.name:
        raise RuntimeError(
            f"File Search Store not found for display name '{store_display_name}'. "
            "Run upload_vector_store.py first."
        )
    return existing.name


def extract_assistant_reply(interaction: Any) -> AssistantReply:
    text_segments: list[str] = []
    citations: list[Citation] = []
    seen_citation_keys: set[str] = set()

    for step in interaction.steps or []:
        if getattr(step, "type", None) != "model_output":
            continue
        for block in getattr(step, "content", None) or []:
            if getattr(block, "type", None) != "text":
                continue
            block_text = (getattr(block, "text", None) or "").strip()
            if block_text:
                text_segments.append(block_text)
            for annotation in getattr(block, "annotations", None) or []:
                if getattr(annotation, "type", None) != "file_citation":
                    continue
                citation = parse_file_citation(annotation)
                dedup_key = citation.article_url or citation.file_name or citation.source
                if dedup_key and dedup_key not in seen_citation_keys:
                    seen_citation_keys.add(dedup_key)
                    citations.append(citation)

    answer_text = "\n\n".join(text_segments).strip()
    if not answer_text:
        answer_text = (getattr(interaction, "output_text", None) or "").strip()

    return AssistantReply(
        interaction_id=getattr(interaction, "id", None) or "",
        answer_text=answer_text,
        citations=tuple(citations),
    )


def parse_file_citation(annotation: Any) -> Citation:
    source = (getattr(annotation, "source", None) or "").strip()
    file_name = (getattr(annotation, "file_name", None) or "").strip()
    metadata = getattr(annotation, "custom_metadata", None) or {}
    article_url = str(metadata.get("article_url") or "").strip()
    return Citation(
        source=source,
        file_name=file_name,
        article_url=article_url,
    )
