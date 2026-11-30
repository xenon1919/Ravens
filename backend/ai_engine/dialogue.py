"""Grounded Two-Host Conversational Script Generator (Kirti)."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from app.config import settings
from app.contracts import DialogueTurn, StudentProfile


class DialogueScript(BaseModel):
    """Structured container for validating LLM dialogue JSON output."""

    turns: list[DialogueTurn] = Field(min_length=2)


class DialogueGenerationError(ValueError):
    """Raised when the LLM fails to produce valid DialogueTurn output after retry."""


def _build_insufficient_evidence_fallback(topic: str, profile: StudentProfile) -> list[DialogueTurn]:
    """Return a safe two-host fallback when retrieved passages lack evidence."""
    return [
        DialogueTurn(
            speaker="host_b",
            text=f"Hey, can we go over {topic} from my uploaded notes?",
            source_chunk_ids=[],
        ),
        DialogueTurn(
            speaker="host_a",
            text=(
                f"I checked your uploaded material for {topic}, and there isn't enough grounded "
                f"content here to teach it accurately without guessing. Try uploading the relevant "
                f"pages or asking about another topic covered in your document."
            ),
            source_chunk_ids=[],
        ),
    ]


def _format_passages_for_dialogue(passages: list[dict[str, Any]]) -> str:
    """Format retrieved passages with chunk_id and page_number for grounded prompting."""
    blocks: list[str] = []
    for p in passages:
        chunk_id = p.get("chunk_id", "")
        page_num = p.get("page_number", "?")
        heading = f" | Heading: {p['heading']}" if p.get("heading") else ""
        text = (p.get("text") or "").strip()
        if chunk_id and text:
            blocks.append(f"[{chunk_id} | Page {page_num}{heading}]\n{text}")
    return "\n\n---\n\n".join(blocks)


def _build_dialogue_prompts(
    topic: str,
    passages: list[dict[str, Any]],
    profile: StudentProfile,
    correction_note: str | None = None,
) -> tuple[str, str]:
    """Construct system and user prompts passing only topic, passages, and StudentProfile."""
    system_prompt = (
        "You are generating a grounded two-host educational audio script for Ravens.\n"
        "Roles:\n"
        "- host_a: The clear, patient explainer/teacher. Explains concepts step-by-step using ONLY "
        "facts supported by the provided textbook passages.\n"
        "- host_b: The curious learner/student-host. Asks clarifying questions, paraphrases key ideas, "
        "and checks examples.\n\n"
        "Strict Grounding Rules:\n"
        "- Every factual explanation MUST be supported by the retrieved passages. Do NOT invent "
        "textbook facts, formulas, dates, or examples not present in the passages.\n"
        "- Every turn must be a JSON object with keys: speaker ('host_a' or 'host_b'), text (non-empty string), "
        "and source_chunk_ids (list of chunk_id strings from the provided passages).\n"
        "- Both host_a and host_b must appear in the dialogue.\n\n"
        "Session Preferences (apply for this episode without assigning permanent learner-style labels):\n"
        f"- Language: {profile.language}\n"
        f"- Tone: {profile.tone}\n"
        f"- Difficulty: {profile.difficulty}\n"
        f"- Focus areas (weak_topics): {', '.join(profile.weak_topics) if profile.weak_topics else 'None'}\n\n"
        'Return strict JSON: {"turns": [{"speaker": "host_a", "text": "...", "source_chunk_ids": ["..."]}]}'
    )

    formatted_passages = _format_passages_for_dialogue(passages)
    user_prompt = f"Topic: {topic}\n\nRetrieved Textbook Passages:\n{formatted_passages}"
    if correction_note:
        user_prompt += f"\n\nPrevious output was invalid ({correction_note}). Fix it and return valid JSON."

    return system_prompt, user_prompt


def _call_dialogue_llm(system_prompt: str, user_prompt: str) -> str:
    """Invoke the configured OpenAI chat model to produce structured dialogue JSON."""
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is not configured; cannot generate dialogue.")

    from openai import OpenAI

    client = OpenAI(api_key=settings.openai_api_key)
    response = client.chat.completions.create(
        model=settings.llm_model,
        temperature=0.3,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content or "{}"


def _parse_and_validate_turns(raw_output: str, valid_chunk_ids: set[str]) -> list[DialogueTurn]:
    """Parse JSON, validate against DialogueTurn Pydantic contract, and verify source_chunk_ids."""
    data = json.loads(raw_output)
    if isinstance(data, list):
        data = {"turns": data}

    script = DialogueScript.model_validate(data)
    turns = script.turns

    speakers = {t.speaker for t in turns}
    if speakers != {"host_a", "host_b"}:
        raise ValueError("Dialogue must include both 'host_a' and 'host_b'.")

    for idx, turn in enumerate(turns):
        if not turn.text.strip():
            raise ValueError(f"Turn {idx} has empty text.")
        unknown_ids = [cid for cid in turn.source_chunk_ids if cid not in valid_chunk_ids]
        if unknown_ids:
            raise ValueError(f"Turn {idx} references unknown source_chunk_ids: {unknown_ids}")
        if turn.speaker == "host_a" and not turn.source_chunk_ids:
            raise ValueError(f"Explainer turn {idx} (host_a) must cite at least one valid source_chunk_id.")

    return turns


def build_two_host_dialogue(
    doc_id: str,
    topic: str,
    passages: list[dict[str, Any]],
    profile: StudentProfile,
    llm_fn: Callable[[str, str], str] | None = None,
) -> list[DialogueTurn]:
    """Generate a grounded two-host dialogue script, retrying once on malformed output."""
    usable_passages = [
        p for p in passages if p.get("chunk_id") and (p.get("text") or "").strip()
    ]
    if not usable_passages:
        return _build_insufficient_evidence_fallback(topic, profile)

    valid_chunk_ids = {str(p["chunk_id"]) for p in usable_passages}
    call_llm = llm_fn or _call_dialogue_llm

    last_error: Exception | None = None
    correction_note: str | None = None

    for _attempt in range(2):  # Initial attempt + 1 retry on malformed output
        system_prompt, user_prompt = _build_dialogue_prompts(
            topic=topic,
            passages=usable_passages,
            profile=profile,
            correction_note=correction_note,
        )
        raw_output = call_llm(system_prompt, user_prompt)
        try:
            return _parse_and_validate_turns(raw_output, valid_chunk_ids)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = exc
            correction_note = str(exc)

    raise DialogueGenerationError(
        f"Failed to generate valid two-host dialogue for '{topic}' after retry: {last_error}"
    )
