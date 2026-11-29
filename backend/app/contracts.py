"""Shared integration contracts between App/Audio/Adaptive (Person A) and RAG/LLM Eval (Person B).

Both teammates should treat this file as the stable interface boundary.
"""

from __future__ import annotations

from typing import Literal, Protocol
from pydantic import BaseModel, Field


class StudentProfile(BaseModel):
    """Adaptive learning profile passed into RAG, Dialogue, and Quiz generators."""

    student_id: str = "demo-student"
    language: str = "English"
    tone: Literal["casual", "academic", "storytelling", "concise"] = "casual"
    speed: float = Field(default=1.0, ge=0.75, le=1.5)
    difficulty: Literal["beginner", "intermediate", "advanced"] = "intermediate"
    weak_topics: list[str] = Field(default_factory=list)
    recent_signals: list[str] = Field(default_factory=list)


class IngestResult(BaseModel):
    """Output of PDF extraction, cleaning, chunking, and pgvector indexing."""

    doc_id: str
    chunk_count: int
    topics: list[str] = Field(default_factory=list)
    status: Literal["indexed", "failed"] = "indexed"


class DialogueTurn(BaseModel):
    """Single conversational turn in the two-host RevisionRadio episode."""

    speaker: Literal["host_a", "host_b"]
    text: str
    source_chunk_ids: list[str] = Field(default_factory=list)


class QAResponse(BaseModel):
    """Grounded answer to a student's push-to-talk or typed question."""

    answer_text: str
    citations: list[str] = Field(default_factory=list)
    detected_struggle_topic: str | None = None
    faithfulness_score: float | None = Field(default=None, ge=0.0, le=1.0)


class QuizQuestion(BaseModel):
    """Quiz question generated from indexed textbook material."""

    question_id: str
    topic: str
    question_text: str
    options: list[str] = Field(default_factory=list)
    difficulty: Literal["beginner", "intermediate", "advanced"] = "intermediate"
    context_chunk_ids: list[str] = Field(default_factory=list)


class EvalResult(BaseModel):
    """LLM-evaluated quiz grading result plus adaptive learning signals."""

    question_id: str
    is_correct: bool
    score: float = Field(ge=0.0, le=1.0)
    feedback: str
    weak_concepts: list[str] = Field(default_factory=list)
    recommended_tone: Literal["casual", "academic", "storytelling", "concise"] | None = None


class AIEngineProtocol(Protocol):
    """Interface implemented by backend/ai_engine (mocked when USE_MOCK_AI=true)."""

    def ingest_document(self, doc_id: str, file_path: str) -> IngestResult:
        """Extract text from PDF, chunk, embed, and store vectors in pgvector."""
        ...

    def generate_dialogue(
        self, doc_id: str, topic: str, profile: StudentProfile
    ) -> list[DialogueTurn]:
        """Retrieve relevant passages and generate a grounded two-host radio script."""
        ...

    def answer_question(
        self, doc_id: str, question_text: str, profile: StudentProfile
    ) -> QAResponse:
        """Answer a student question grounded in indexed textbook chunks."""
        ...

    def generate_quiz(
        self,
        doc_id: str,
        topic: str,
        focus_concepts: list[str],
        difficulty: str,
        num_questions: int = 3,
    ) -> list[QuizQuestion]:
        """Generate grounded quiz questions targeting weak or selected concepts."""
        ...

    def evaluate_answer(
        self,
        question: QuizQuestion,
        student_answer: str,
        doc_id: str,
    ) -> EvalResult:
        """Evaluate student quiz answer using LLM rubric + textbook grounding."""
        ...
