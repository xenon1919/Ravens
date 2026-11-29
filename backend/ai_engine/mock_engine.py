"""Mock AI Engine so Person A can build & test UI, STT/TTS, and Adaptive Loop immediately."""

from app.contracts import (
    DialogueTurn,
    EvalResult,
    IngestResult,
    QAResponse,
    QuizQuestion,
    StudentProfile,
)


class MockAIEngine:
    """Deterministic mock implementation of AIEngineProtocol."""

    def ingest_document(self, doc_id: str, file_path: str) -> IngestResult:
        return IngestResult(
            doc_id=doc_id,
            chunk_count=18,
            topics=[
                "Photosynthesis Overview",
                "Light-Dependent Reactions",
                "Calvin Cycle & Carbon Fixation",
            ],
            status="indexed",
        )

    def generate_dialogue(
        self, doc_id: str, topic: str, profile: StudentProfile
    ) -> list[DialogueTurn]:
        weak_note = (
            f" Let's spend extra time breaking down {', '.join(profile.weak_topics)}."
            if profile.weak_topics
            else ""
        )
        return [
            DialogueTurn(
                speaker="host_a",
                text=f"Welcome back to RevisionRadio! Today we are diving into {topic} in a {profile.tone} style.{weak_note}",
                source_chunk_ids=[f"{doc_id}:chunk_1"],
            ),
            DialogueTurn(
                speaker="host_b",
                text=f"Right! Think of {topic} as a two-stage factory: first capturing light energy into ATP and NADPH, then using that energy to build glucose.",
                source_chunk_ids=[f"{doc_id}:chunk_2"],
            ),
            DialogueTurn(
                speaker="host_a",
                text="And notice how difficulty adapts to you—if anything feels tricky, hit Push-to-Talk and interrupt us anytime!",
                source_chunk_ids=[f"{doc_id}:chunk_3"],
            ),
        ]

    def answer_question(
        self, doc_id: str, question_text: str, profile: StudentProfile
    ) -> QAResponse:
        lowered = question_text.lower()
        struggle = "Calvin Cycle" if "calvin" in lowered else "Light-Dependent Reactions"
        return QAResponse(
            answer_text=(
                f"Great question! Based on your textbook, {struggle} relies on ATP and NADPH "
                f"produced in the thylakoid membrane to convert CO2 into sugars."
            ),
            citations=[f"{doc_id}:chunk_2 (p. 14)"],
            detected_struggle_topic=struggle,
            faithfulness_score=0.94,
        )

    def generate_quiz(
        self,
        doc_id: str,
        topic: str,
        focus_concepts: list[str],
        difficulty: str,
        num_questions: int = 3,
    ) -> list[QuizQuestion]:
        target = focus_concepts[0] if focus_concepts else topic
        questions = [
            QuizQuestion(
                question_id="q1",
                topic=target,
                question_text=f"What are the two main energy-carrier molecules sent from light reactions to the Calvin cycle?",
                options=["ATP and NADPH", "Glucose and Oxygen", "DNA and RNA", "CO2 and Water"],
                difficulty=difficulty if difficulty in ("beginner", "intermediate", "advanced") else "intermediate",
                context_chunk_ids=[f"{doc_id}:chunk_2"],
            ),
            QuizQuestion(
                question_id="q2",
                topic=topic,
                question_text=f"In your own words, why does {target} stop in complete darkness even if CO2 is present?",
                options=[],
                difficulty=difficulty if difficulty in ("beginner", "intermediate", "advanced") else "intermediate",
                context_chunk_ids=[f"{doc_id}:chunk_3"],
            ),
        ]
        return questions[:num_questions]

    def evaluate_answer(
        self,
        question: QuizQuestion,
        student_answer: str,
        doc_id: str,
    ) -> EvalResult:
        ans = student_answer.strip().lower()
        if question.question_id == "q1":
            correct = "atp" in ans and "nadph" in ans
            return EvalResult(
                question_id=question.question_id,
                is_correct=correct,
                score=1.0 if correct else 0.2,
                feedback=(
                    "Spot on! ATP provides chemical energy and NADPH supplies reducing electrons."
                    if correct
                    else "Not quite—review how light reactions charge ATP and NADPH for carbon fixation."
                ),
                weak_concepts=[] if correct else [question.topic],
                recommended_tone=None if correct else "storytelling",
            )

        correct = len(ans) >= 12 and ("atp" in ans or "nadph" in ans or "light" in ans)
        return EvalResult(
            question_id=question.question_id,
            is_correct=correct,
            score=0.85 if correct else 0.35,
            feedback=(
                "Solid explanation grounded in the dependency on light-reaction products."
                if correct
                else "Try connecting the dark reactions back to ATP/NADPH supply from light reactions."
            ),
            weak_concepts=[] if correct else [question.topic],
            recommended_tone=None if correct else "storytelling",
        )
