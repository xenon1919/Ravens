"""Quiz Generation, LLM Answer Evaluation & RAG Faithfulness Evals (Kirti)."""

from app.contracts import EvalResult, QuizQuestion


def generate_grounded_quiz(
    doc_id: str,
    topic: str,
    passages: list[dict],
    difficulty: str,
    num_questions: int = 3,
) -> list[QuizQuestion]:
    """TODO (Kirti): Generate quiz questions strictly grounded in retrieved passages."""
    raise NotImplementedError("Implement grounded quiz generation.")


def evaluate_quiz_answer(
    question: QuizQuestion,
    student_answer: str,
    passages: list[dict],
) -> EvalResult:
    """TODO (Kirti): Grade answer via LLM rubric against passages + extract weak_concepts."""
    raise NotImplementedError("Implement LLM quiz answer evaluation.")


def score_faithfulness(generated_text: str, passages: list[dict]) -> float:
    """TODO (Kirti): LLM-as-judge faithfulness / groundedness eval for Wispr Round 2 metrics."""
    raise NotImplementedError("Implement RAG faithfulness eval.")
