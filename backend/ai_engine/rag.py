"""RAG Retrieval, Grounded Q&A, and Main AI Engine Facade (Person B)."""

from app.contracts import (
    DialogueTurn,
    EvalResult,
    IngestResult,
    QAResponse,
    QuizQuestion,
    StudentProfile,
)
from ai_engine.dialogue import build_two_host_dialogue
from ai_engine.evals import evaluate_quiz_answer, generate_grounded_quiz
from ai_engine.ingest import extract_and_chunk_pdf, index_chunks_in_pgvector


def retrieve_passages(doc_id: str, query: str, top_k: int = 5) -> list[dict]:
    """TODO (Person B): Query pgvector for top-k relevant textbook passages."""
    raise NotImplementedError("Implement pgvector similarity retrieval here.")


class RavensAIEngine:
    """Production AI engine implementing AIEngineProtocol (set USE_MOCK_AI=false to activate)."""

    def ingest_document(self, doc_id: str, file_path: str) -> IngestResult:
        chunks = extract_and_chunk_pdf(file_path)
        return index_chunks_in_pgvector(doc_id, chunks)

    def generate_dialogue(
        self, doc_id: str, topic: str, profile: StudentProfile
    ) -> list[DialogueTurn]:
        passages = retrieve_passages(doc_id, f"{topic} {' '.join(profile.weak_topics)}", top_k=6)
        return build_two_host_dialogue(doc_id, topic, passages, profile)

    def answer_question(
        self, doc_id: str, question_text: str, profile: StudentProfile
    ) -> QAResponse:
        """TODO (Person B): Retrieve passages, generate grounded answer, run faithfulness eval."""
        passages = retrieve_passages(doc_id, question_text, top_k=4)
        raise NotImplementedError(f"Wire grounded Q&A LLM call using {len(passages)} passages.")

    def generate_quiz(
        self,
        doc_id: str,
        topic: str,
        focus_concepts: list[str],
        difficulty: str,
        num_questions: int = 3,
    ) -> list[QuizQuestion]:
        passages = retrieve_passages(doc_id, f"{topic} {' '.join(focus_concepts)}", top_k=5)
        return generate_grounded_quiz(doc_id, topic, passages, difficulty, num_questions)

    def evaluate_answer(
        self,
        question: QuizQuestion,
        student_answer: str,
        doc_id: str,
    ) -> EvalResult:
        passages = retrieve_passages(doc_id, question.question_text, top_k=3)
        return evaluate_quiz_answer(question, student_answer, passages)
