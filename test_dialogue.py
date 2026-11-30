"""Unit tests for Phase 3 two-host grounded dialogue generation."""

from __future__ import annotations

import json

import pytest

from app.contracts import DialogueTurn, StudentProfile
from ai_engine.dialogue import DialogueGenerationError, build_two_host_dialogue


SAMPLE_PASSAGES = [
    {
        "chunk_id": "doc_bio:chunk_0",
        "page_number": 1,
        "heading": "Photosynthesis Overview",
        "text": "Photosynthesis converts light energy into chemical energy inside chloroplasts.",
    },
    {
        "chunk_id": "doc_bio:chunk_1",
        "page_number": 2,
        "heading": "Calvin Cycle",
        "text": "The Calvin cycle uses ATP and NADPH to fix CO2 into glucose.",
    },
]


def test_valid_two_host_dialogue_roles_validation_and_source_ids():
    captured_prompts: list[tuple[str, str]] = []

    def _fake_llm(system_prompt: str, user_prompt: str) -> str:
        captured_prompts.append((system_prompt, user_prompt))
        return json.dumps(
            {
                "turns": [
                    {
                        "speaker": "host_a",
                        "text": "Photosynthesis happens inside chloroplasts, turning light into chemical energy.",
                        "source_chunk_ids": ["doc_bio:chunk_0"],
                    },
                    {
                        "speaker": "host_b",
                        "text": "Got it! So how does the plant actually build glucose from CO2?",
                        "source_chunk_ids": ["doc_bio:chunk_1"],
                    },
                    {
                        "speaker": "host_a",
                        "text": "That's the Calvin cycle, which uses ATP and NADPH to fix CO2 into glucose.",
                        "source_chunk_ids": ["doc_bio:chunk_1"],
                    },
                ]
            }
        )

    profile = StudentProfile(
        student_id="student_1",
        language="Hindi-English",
        tone="storytelling",
        difficulty="beginner",
        weak_topics=["Calvin Cycle"],
    )
    turns = build_two_host_dialogue(
        doc_id="doc_bio",
        topic="Photosynthesis",
        passages=SAMPLE_PASSAGES,
        profile=profile,
        llm_fn=_fake_llm,
    )

    assert len(turns) == 3
    assert all(isinstance(t, DialogueTurn) for t in turns)
    assert {t.speaker for t in turns} == {"host_a", "host_b"}

    valid_ids = {p["chunk_id"] for p in SAMPLE_PASSAGES}
    for turn in turns:
        assert set(turn.source_chunk_ids).issubset(valid_ids)
        if turn.speaker == "host_a":
            assert len(turn.source_chunk_ids) >= 1

    sys_prompt, usr_prompt = captured_prompts[0]
    assert "Hindi-English" in sys_prompt
    assert "storytelling" in sys_prompt
    assert "beginner" in sys_prompt
    assert "Calvin Cycle" in sys_prompt
    assert "Photosynthesis" in usr_prompt


def test_retries_once_on_malformed_or_hallucinated_output():
    attempts = 0
    seen_user_prompts: list[str] = []

    def _flaky_llm(_system_prompt: str, user_prompt: str) -> str:
        nonlocal attempts
        attempts += 1
        seen_user_prompts.append(user_prompt)
        if attempts == 1:
            # Malformed / hallucinated chunk ID on first attempt
            return json.dumps(
                {
                    "turns": [
                        {
                            "speaker": "host_a",
                            "text": "Invented claim.",
                            "source_chunk_ids": ["doc_bio:nonexistent_chunk"],
                        },
                        {
                            "speaker": "host_b",
                            "text": "Interesting!",
                            "source_chunk_ids": [],
                        },
                    ]
                }
            )
        return json.dumps(
            {
                "turns": [
                    {
                        "speaker": "host_a",
                        "text": "Chloroplasts convert light energy into chemical energy.",
                        "source_chunk_ids": ["doc_bio:chunk_0"],
                    },
                    {
                        "speaker": "host_b",
                        "text": "And the Calvin cycle fixes CO2 into glucose, right?",
                        "source_chunk_ids": ["doc_bio:chunk_1"],
                    },
                ]
            }
        )

    turns = build_two_host_dialogue(
        doc_id="doc_bio",
        topic="Photosynthesis",
        passages=SAMPLE_PASSAGES,
        profile=StudentProfile(),
        llm_fn=_flaky_llm,
    )

    assert attempts == 2
    assert len(turns) == 2
    assert "Previous output was invalid" in seen_user_prompts[1]


def test_raises_after_retry_if_still_invalid():
    def _broken_llm(_system_prompt: str, _user_prompt: str) -> str:
        return "{not valid json"

    with pytest.raises(DialogueGenerationError, match="after retry"):
        build_two_host_dialogue(
            doc_id="doc_bio",
            topic="Photosynthesis",
            passages=SAMPLE_PASSAGES,
            profile=StudentProfile(),
            llm_fn=_broken_llm,
        )


def test_insufficient_evidence_triggers_safe_fallback_without_llm():
    called = False

    def _fail_if_called(*_args, **_kwargs) -> str:
        nonlocal called
        called = True
        return "{}"

    turns = build_two_host_dialogue(
        doc_id="doc_bio",
        topic="Quantum Gravity",
        passages=[],
        profile=StudentProfile(),
        llm_fn=_fail_if_called,
    )

    assert called is False
    assert len(turns) == 2
    assert {t.speaker for t in turns} == {"host_a", "host_b"}
    assert all(t.source_chunk_ids == [] for t in turns)
    assert "enough grounded content" in turns[1].text.lower()
