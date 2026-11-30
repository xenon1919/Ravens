"""Quiz Generation, LLM Answer Evaluation & RAG Faithfulness Evals (Kirti)."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError

from app.config import settings
from app.contracts import EvalResult, QuizQuestion

_ANSWER_KEY_LOCK = threading.Lock()
_SERVER_ANSWER_KEYS: dict[tuple[str, str], dict[str, Any]] = {}


class QuizGenerationError(ValueError):
    """Raised when quiz generation fails validation after retry."""


class _GeneratedMCQItem(BaseModel):
    topic: str = Field(min_length=1)
    question_text: str = Field(min_length=5)
    options: list[str] = Field(min_length=4, max_length=4)
    correct_option: str = Field(min_length=1)
    explanation: str = ""
    context_chunk_ids: list[str] = Field(min_length=1)


class _GeneratedQuizPayload(BaseModel):
    questions: list[_GeneratedMCQItem] = Field(min_length=1)


def clear_answer_keys() -> None:
    """Clear stored server-side quiz answer keys (for testing)."""
    with _ANSWER_KEY_LOCK:
        _SERVER_ANSWER_KEYS.clear()


def get_stored_answer_key(doc_id: str, question_id: str) -> dict[str, Any] | None:
    """Retrieve stored server-side answer key for (doc_id, question_id)."""
    with _ANSWER_KEY_LOCK:
        if (doc_id, question_id) in _SERVER_ANSWER_KEYS:
            return dict(_SERVER_ANSWER_KEYS[(doc_id, question_id)])
        # Fallback lookup by question_id if doc_id was not scoped
        for (_d, qid), payload in _SERVER_ANSWER_KEYS.items():
            if qid == question_id:
                return dict(payload)
    return None


def _store_answer_key(doc_id: str, question_id: str, payload: dict[str, Any]) -> None:
    with _ANSWER_KEY_LOCK:
        _SERVER_ANSWER_KEYS[(doc_id, question_id)] = payload


def _call_eval_llm(system_prompt: str, user_prompt: str) -> str:
    """Invoke the configured OpenAI chat model for quiz generation or open-ended grading."""
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is not configured; cannot run LLM quiz/eval call.")

    from openai import OpenAI

    client = OpenAI(api_key=settings.openai_api_key)
    response = client.chat.completions.create(
        model=settings.llm_model,
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content or "{}"


def _format_passages_for_quiz(passages: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for p in passages:
        cid = p.get("chunk_id", "")
        page_num = p.get("page_number", "?")
        text = (p.get("text") or "").strip()
        if cid and text:
            blocks.append(f"[{cid} | Page {page_num}]\n{text}")
    return "\n\n---\n\n".join(blocks)


def generate_grounded_quiz(
    doc_id: str,
    topic: str,
    passages: list[dict[str, Any]],
    difficulty: str,
    num_questions: int = 5,
    llm_fn: Callable[[str, str], str] | None = None,
) -> list[QuizQuestion]:
    """Generate 5-8 (or requested count) grounded MCQs and store answer keys server-side."""
    usable_passages = [p for p in passages if p.get("chunk_id") and (p.get("text") or "").strip()]
    if not usable_passages:
        return []

    target_count = max(1, min(8, int(num_questions)))
    resolved_difficulty = difficulty if difficulty in ("beginner", "intermediate", "advanced") else "intermediate"
    valid_chunk_ids = {str(p["chunk_id"]) for p in usable_passages}
    context_text = _format_passages_for_quiz(usable_passages)
    call_llm = llm_fn or _call_eval_llm

    last_error: Exception | None = None
    correction_note: str | None = None

    for _attempt in range(2):
        system_prompt = (
            "You are generating grounded multiple-choice revision questions for Ravens.\n"
            f"Generate exactly {target_count} multiple-choice questions at '{resolved_difficulty}' difficulty "
            f"about '{topic}' using ONLY the provided textbook passages.\n"
            "Rules:\n"
            "- Each question must have exactly 4 distinct options.\n"
            "- 'correct_option' must match one of the 4 'options' verbatim.\n"
            "- 'context_chunk_ids' must contain only chunk_ids from the provided passages.\n"
            'Return strict JSON: {"questions": [{"topic": "...", "question_text": "...", '
            '"options": ["...", "...", "...", "..."], "correct_option": "...", '
            '"explanation": "...", "context_chunk_ids": ["..."]}]}'
        )
        user_prompt = f"Retrieved Passages:\n{context_text}"
        if correction_note:
            user_prompt += f"\n\nPrevious output was invalid ({correction_note}). Fix and return valid JSON."

        raw = call_llm(system_prompt, user_prompt)
        try:
            payload = _GeneratedQuizPayload.model_validate(json.loads(raw))
            questions: list[QuizQuestion] = []
            for idx, item in enumerate(payload.questions[:target_count]):
                cleaned_options = [opt.strip() for opt in item.options if opt.strip()]
                if len(cleaned_options) != 4 or len(set(cleaned_options)) != 4:
                    raise ValueError(f"Question {idx} must have 4 distinct non-empty options.")
                if item.correct_option.strip() not in cleaned_options:
                    raise ValueError(f"Question {idx} correct_option must match one of its options.")
                valid_refs = [cid for cid in item.context_chunk_ids if cid in valid_chunk_ids]
                if not valid_refs:
                    raise ValueError(f"Question {idx} has no valid context_chunk_ids from passages.")

                qid = f"{doc_id}_q_{uuid4().hex[:8]}"
                _store_answer_key(
                    doc_id=doc_id,
                    question_id=qid,
                    payload={
                        "correct_option": item.correct_option.strip(),
                        "explanation": item.explanation.strip(),
                        "topic": item.topic.strip(),
                        "options": cleaned_options,
                    },
                )
                questions.append(
                    QuizQuestion(
                        question_id=qid,
                        topic=item.topic.strip(),
                        question_text=item.question_text.strip(),
                        options=cleaned_options,
                        difficulty=resolved_difficulty,
                        context_chunk_ids=valid_refs,
                    )
                )
            return questions
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = exc
            correction_note = str(exc)

    raise QuizGenerationError(f"Failed to generate grounded quiz after retry: {last_error}")


def _resolve_objective_choice(student_answer: str, options: list[str]) -> str:
    """Resolve letter/number shortcuts (A/B/C/D or 1/2/3/4) or exact text to an option string."""
    cleaned = (student_answer or "").strip()
    if not cleaned or not options:
        return cleaned

    upper = cleaned.upper()
    letter_map = {"A": 0, "B": 1, "C": 2, "D": 3}
    if upper in letter_map and letter_map[upper] < len(options):
        return options[letter_map[upper]]
    if cleaned.isdigit():
        idx = int(cleaned) - 1
        if 0 <= idx < len(options):
            return options[idx]
    return cleaned


def evaluate_quiz_answer(
    question: QuizQuestion,
    student_answer: str,
    passages: list[dict[str, Any]],
    doc_id: str = "",
    llm_fn: Callable[[str, str], str] | None = None,
) -> EvalResult:
    """Grade objective MCQs deterministically against server-side answer key; LLM fallback for open-ended."""
    answer_key = get_stored_answer_key(doc_id, question.question_id)
    if answer_key is not None:
        correct_option = str(answer_key["correct_option"]).strip()
        options = question.options or answer_key.get("options", [])
        resolved_student = _resolve_objective_choice(student_answer, options)
        is_correct = resolved_student.casefold() == correct_option.casefold()
        explanation = answer_key.get("explanation") or ""

        if is_correct:
            feedback = f"Correct! {explanation}".strip()
            return EvalResult(
                question_id=question.question_id,
                is_correct=True,
                score=1.0,
                feedback=feedback,
                weak_concepts=[],
                recommended_tone=None,
            )

        feedback = f"Not quite. The correct answer is '{correct_option}'. {explanation}".strip()
        return EvalResult(
            question_id=question.question_id,
            is_correct=False,
            score=0.0,
            feedback=feedback,
            weak_concepts=[question.topic],
            recommended_tone="storytelling",
        )

    # Fallback: open-ended or unkeyed question graded via LLM rubric against passages.
    context_text = _format_passages_for_quiz(passages)
    system_prompt = (
        "You are grading a student's quiz answer strictly against the provided textbook passages. "
        "Return strict JSON: {\"is_correct\": bool, \"score\": float_0_to_1, "
        "\"feedback\": string, \"weak_concepts\": [string], \"recommended_tone\": \"storytelling\"|null}."
    )
    user_prompt = (
        f"Question ({question.topic}): {question.question_text}\n"
        f"Student Answer: {student_answer}\n\n"
        f"Textbook Passages:\n{context_text}"
    )
    call_llm = llm_fn or _call_eval_llm
    data = json.loads(call_llm(system_prompt, user_prompt))
    return EvalResult(
        question_id=question.question_id,
        is_correct=bool(data.get("is_correct", False)),
        score=round(max(0.0, min(1.0, float(data.get("score", 0.0)))), 4),
        feedback=str(data.get("feedback", "")).strip() or "Reviewed against textbook material.",
        weak_concepts=list(data.get("weak_concepts", [])),
        recommended_tone=data.get("recommended_tone"),
    )


def _call_faithfulness_llm(system_prompt: str, user_prompt: str) -> str:
    """Invoke the configured LLM-as-judge to score groundedness."""
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is not configured; cannot score faithfulness.")

    from openai import OpenAI

    client = OpenAI(api_key=settings.openai_api_key)
    response = client.chat.completions.create(
        model=settings.llm_model,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content or "{}"


def score_faithfulness(
    generated_text: str,
    passages: list[dict[str, Any]],
    llm_fn: Callable[[str, str], str] | None = None,
) -> float:
    """LLM-as-judge faithfulness / groundedness score in [0.0, 1.0]."""
    cleaned_answer = (generated_text or "").strip()
    if not cleaned_answer or not passages:
        return 0.0

    context_blocks = [
        f"[{p.get('chunk_id', 'chunk')} | Page {p.get('page_number', '?')}]\n{(p.get('text') or '').strip()}"
        for p in passages
        if (p.get("text") or "").strip()
    ]
    if not context_blocks:
        return 0.0

    system_prompt = (
        "You are a strict RAG faithfulness judge. Given retrieved textbook passages and a generated answer, "
        "score what fraction of factual claims in the answer are directly supported by the passages. "
        "Return strict JSON: {\"faithfulness_score\": <float between 0.0 and 1.0>}."
    )
    user_prompt = (
        f"Retrieved Passages:\n{chr(10).join(context_blocks)}\n\n"
        f"Generated Answer:\n{cleaned_answer}"
    )

    call_llm = llm_fn or _call_faithfulness_llm
    raw = call_llm(system_prompt, user_prompt)
    data = json.loads(raw)
    score = float(data["faithfulness_score"])
    return round(max(0.0, min(1.0, score)), 4)


class IngestionEvalMetrics(BaseModel):
    pdfs_tested: int
    valid_indexed: int
    clear_errors_raised: int
    total_chunks: int
    all_chunks_have_page_metadata: bool


class RetrievalEvalMetrics(BaseModel):
    queries_tested: int
    recall_at_5: float
    mrr: float
    all_sources_have_metadata: bool


class GroundingEvalMetrics(BaseModel):
    answerable_tested: int
    unanswerable_tested: int
    abstention_rate: float
    citations_resolve_rate: float
    mean_faithfulness_score: float


class DialogueEvalMetrics(BaseModel):
    turns_count: int
    schema_valid: bool
    both_hosts_present: bool
    all_source_ids_exist: bool


class QuizEvalMetrics(BaseModel):
    questions_generated: int
    right_answers_graded_correct: bool
    wrong_answers_graded_incorrect: bool
    all_feedback_non_empty: bool


class LearningEvalMetrics(BaseModel):
    pre_quiz_avg: float | None = None
    post_quiz_avg: float | None = None
    score_delta: float | None = None
    retention_7d_avg: float | None = None
    measured: bool = False


class Phase6EvaluationReport(BaseModel):
    ingestion: IngestionEvalMetrics
    retrieval: RetrievalEvalMetrics
    grounding: GroundingEvalMetrics
    dialogue: DialogueEvalMetrics
    quiz: QuizEvalMetrics
    learning: LearningEvalMetrics


def compute_learning_outcomes(
    pre_scores: list[float] | None = None,
    post_scores: list[float] | None = None,
    retention_7d_scores: list[float] | None = None,
) -> LearningEvalMetrics:
    """Compute honest pre/post and optional 7-day retention metrics without fabricating targets."""
    if not pre_scores or not post_scores:
        return LearningEvalMetrics(measured=False)

    pre_avg = round(sum(pre_scores) / len(pre_scores), 4)
    post_avg = round(sum(post_scores) / len(post_scores), 4)
    delta = round(post_avg - pre_avg, 4)
    ret_avg = (
        round(sum(retention_7d_scores) / len(retention_7d_scores), 4)
        if retention_7d_scores
        else None
    )
    return LearningEvalMetrics(
        pre_quiz_avg=pre_avg,
        post_quiz_avg=post_avg,
        score_delta=delta,
        retention_7d_avg=ret_avg,
        measured=True,
    )
