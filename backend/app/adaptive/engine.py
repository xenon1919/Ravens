"""Adaptive learning loop (Person A: Student profile state & session adjustments)."""

from sqlalchemy.orm import Session

from app.contracts import EvalResult, QAResponse, StudentProfile
from app.db.models import StudentProfileModel

MAX_RECENT_SIGNALS = 10
MAX_WEAK_TOPICS = 5


def get_or_create_profile(db: Session, student_id: str) -> StudentProfile:
    """Fetch existing student profile or initialize default starting preferences."""
    row = db.get(StudentProfileModel, student_id)
    if row is None:
        row = StudentProfileModel(student_id=student_id)
        db.add(row)
        db.commit()
        db.refresh(row)

    return StudentProfile(
        student_id=row.student_id,
        language=row.language,
        tone=row.tone,  # type: ignore[arg-type]
        speed=row.speed,
        difficulty=row.difficulty,  # type: ignore[arg-type]
        weak_topics=list(row.weak_topics or []),
        recent_signals=list(row.recent_signals or []),
    )


def update_preferences(db: Session, profile: StudentProfile) -> StudentProfile:
    """Persist user-selected starting or manual preference updates."""
    row = db.get(StudentProfileModel, profile.student_id)
    if row is None:
        row = StudentProfileModel(student_id=profile.student_id)
        db.add(row)

    row.language = profile.language
    row.tone = profile.tone
    row.speed = profile.speed
    row.difficulty = profile.difficulty
    db.commit()
    db.refresh(row)
    return get_or_create_profile(db, profile.student_id)


def _merge_unique(existing: list[str], additions: list[str], limit: int) -> list[str]:
    merged = [item for item in existing if item]
    for item in additions:
        if item and item not in merged:
            merged.append(item)
    return merged[-limit:]


def apply_qa_signal(db: Session, student_id: str, qa: QAResponse) -> StudentProfile:
    """Collect a push-to-talk Q&A signal and adjust focus topics without locking style."""
    row = db.get(StudentProfileModel, student_id)
    if row is None:
        get_or_create_profile(db, student_id)
        row = db.get(StudentProfileModel, student_id)
        assert row is not None

    if qa.detected_struggle_topic:
        row.weak_topics = _merge_unique(
            list(row.weak_topics or []), [qa.detected_struggle_topic], MAX_WEAK_TOPICS
        )
        row.recent_signals = _merge_unique(
            list(row.recent_signals or []),
            [f"Asked follow-up on: {qa.detected_struggle_topic}"],
            MAX_RECENT_SIGNALS,
        )
        db.commit()
    return get_or_create_profile(db, student_id)


def apply_quiz_signal(
    db: Session, student_id: str, topic: str, eval_result: EvalResult
) -> StudentProfile:
    """Analyze quiz evaluation and dynamically adapt next-session parameters."""
    row = db.get(StudentProfileModel, student_id)
    if row is None:
        get_or_create_profile(db, student_id)
        row = db.get(StudentProfileModel, student_id)
        assert row is not None

    weak_topics = list(row.weak_topics or [])
    signals = list(row.recent_signals or [])

    if eval_result.is_correct and eval_result.score >= 0.8:
        # Remove mastered topic so assumptions are never permanent
        weak_topics = [t for t in weak_topics if t.lower() != topic.lower()]
        signals = _merge_unique(signals, [f"Mastered check on {topic}"], MAX_RECENT_SIGNALS)
        if row.difficulty == "beginner":
            row.difficulty = "intermediate"
    else:
        additions = eval_result.weak_concepts or [topic]
        weak_topics = _merge_unique(weak_topics, additions, MAX_WEAK_TOPICS)
        signals = _merge_unique(
            signals, [f"Needs reinforcement on {', '.join(additions)}"], MAX_RECENT_SIGNALS
        )
        if eval_result.score < 0.5 and row.difficulty != "beginner":
            row.difficulty = "beginner"

    if eval_result.recommended_tone:
        row.tone = eval_result.recommended_tone

    row.weak_topics = weak_topics
    row.recent_signals = signals
    db.commit()
    return get_or_create_profile(db, student_id)
