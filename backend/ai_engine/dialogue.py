"""Grounded Two-Host Conversational Script Generator (Person B)."""

from app.contracts import DialogueTurn, StudentProfile


def build_two_host_dialogue(
    doc_id: str,
    topic: str,
    passages: list[dict],
    profile: StudentProfile,
) -> list[DialogueTurn]:
    """TODO (Person B): Prompt LLM to produce structured DialogueTurn JSON grounded in passages.

    Must respect profile.language, profile.tone, profile.difficulty, and profile.weak_topics.
    """
    raise NotImplementedError("Implement two-host grounded dialogue generation.")
