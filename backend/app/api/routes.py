"""FastAPI REST API routes for Ravens (Rishi)."""

from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ai_engine import get_ai_engine
from app.adaptive.engine import (
    apply_qa_signal,
    apply_quiz_signal,
    get_or_create_profile,
    reset_adaptive_signals,
    update_preferences,
)
from app.audio.stt import transcribe_audio
from app.audio.tts import synthesize_dialogue, synthesize_reply
from app.config import settings
from app.contracts import DialogueTurn, EvalResult, QAResponse, QuizQuestion, StudentProfile
from app.db.database import get_db
from app.db.models import DocumentModel, EpisodeModel, QuizAttemptModel

router = APIRouter(prefix="/api")


class EpisodeRequest(BaseModel):
    doc_id: str
    topic: str
    student_id: str = "demo-student"


class EpisodeResponse(BaseModel):
    episode_id: str
    doc_id: str
    topic: str
    audio_url: str
    dialogue: list[DialogueTurn]
    profile_used: StudentProfile


class QuizGenerateRequest(BaseModel):
    doc_id: str
    topic: str
    student_id: str = "demo-student"
    num_questions: int = 2


class QuizSubmitRequest(BaseModel):
    student_id: str = "demo-student"
    doc_id: str
    question: QuizQuestion
    student_answer: str


class QuizSubmitResponse(BaseModel):
    evaluation: EvalResult
    updated_profile: StudentProfile


class AskResponse(BaseModel):
    transcript: str
    qa: QAResponse
    answer_audio_url: str
    updated_profile: StudentProfile


@router.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "mock_ai": settings.use_mock_ai,
        "tts_provider": settings.tts_provider,
        "stt_provider": settings.stt_provider,
    }


@router.post("/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> dict:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

    doc_id = f"doc_{uuid4().hex[:10]}"
    dest = settings.storage_dir / "pdfs" / f"{doc_id}.pdf"
    dest.write_bytes(content)

    ai = get_ai_engine()
    try:
        ingest_res = ai.ingest_document(doc_id=doc_id, file_path=str(dest))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    topics = ingest_res.topics or ["Overview"]
    row = DocumentModel(
        doc_id=doc_id,
        filename=file.filename,
        file_path=str(dest),
        chunk_count=ingest_res.chunk_count,
        topics=topics,
        status=ingest_res.status,
    )
    db.add(row)
    db.commit()
    return {
        "doc_id": doc_id,
        "filename": file.filename,
        "chunk_count": ingest_res.chunk_count,
        "topics": topics,
        "status": ingest_res.status,
    }


@router.get("/documents")
def list_documents(db: Session = Depends(get_db)) -> list[dict]:
    rows = db.query(DocumentModel).order_by(DocumentModel.created_at.desc()).all()
    return [
        {
            "doc_id": r.doc_id,
            "filename": r.filename,
            "chunk_count": r.chunk_count,
            "topics": r.topics,
            "status": r.status,
        }
        for r in rows
    ]


@router.get("/profile/{student_id}", response_model=StudentProfile)
def get_profile(student_id: str, db: Session = Depends(get_db)) -> StudentProfile:
    return get_or_create_profile(db, student_id)


@router.put("/profile", response_model=StudentProfile)
def save_profile(profile: StudentProfile, db: Session = Depends(get_db)) -> StudentProfile:
    return update_preferences(db, profile)


@router.post("/profile/reset/{student_id}", response_model=StudentProfile)
def reset_profile(student_id: str, db: Session = Depends(get_db)) -> StudentProfile:
    return reset_adaptive_signals(db, student_id)


@router.post("/episodes/generate", response_model=EpisodeResponse)
def generate_episode(req: EpisodeRequest, db: Session = Depends(get_db)) -> EpisodeResponse:
    doc = db.get(DocumentModel, req.doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document '{req.doc_id}' not found.")

    profile = get_or_create_profile(db, req.student_id)
    ai = get_ai_engine()
    turns = ai.generate_dialogue(doc_id=req.doc_id, topic=req.topic, profile=profile)

    episode_id = f"ep_{uuid4().hex[:10]}"
    audio_url = synthesize_dialogue(episode_id=episode_id, turns=turns, speed=profile.speed)

    row = EpisodeModel(
        episode_id=episode_id,
        doc_id=req.doc_id,
        student_id=req.student_id,
        topic=req.topic,
        dialogue=[t.model_dump() for t in turns],
        audio_url=audio_url,
    )
    db.add(row)
    db.commit()

    return EpisodeResponse(
        episode_id=episode_id,
        doc_id=req.doc_id,
        topic=req.topic,
        audio_url=audio_url,
        dialogue=turns,
        profile_used=profile,
    )


@router.get("/episodes")
def list_episodes(
    doc_id: str | None = Query(None),
    student_id: str = Query("demo-student"),
    db: Session = Depends(get_db),
) -> list[dict]:
    query = db.query(EpisodeModel).filter(EpisodeModel.student_id == student_id)
    if doc_id:
        query = query.filter(EpisodeModel.doc_id == doc_id)
    rows = query.order_by(EpisodeModel.created_at.desc()).limit(20).all()
    return [
        {
            "episode_id": r.episode_id,
            "doc_id": r.doc_id,
            "topic": r.topic,
            "audio_url": r.audio_url,
            "dialogue": r.dialogue,
        }
        for r in rows
    ]


@router.post("/ask", response_model=AskResponse)
async def ask_question(
    doc_id: str = Form(...),
    student_id: str = Form("demo-student"),
    question_text: str | None = Form(None),
    audio: UploadFile | None = File(None),
    db: Session = Depends(get_db),
) -> AskResponse:
    if db.get(DocumentModel, doc_id) is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")

    audio_path = None
    if audio is not None:
        audio_bytes = await audio.read()
        if audio_bytes:
            audio_path = settings.storage_dir / "audio" / f"ptt_{uuid4().hex[:8]}.webm"
            audio_path.write_bytes(audio_bytes)

    transcript = transcribe_audio(audio_path, fallback_text=question_text)
    profile = get_or_create_profile(db, student_id)

    ai = get_ai_engine()
    qa = ai.answer_question(doc_id=doc_id, question_text=transcript, profile=profile)
    updated_profile = apply_qa_signal(db, student_id, qa)
    answer_audio_url = synthesize_reply(uuid4().hex[:8], qa.answer_text, speed=profile.speed)

    return AskResponse(
        transcript=transcript,
        qa=qa,
        answer_audio_url=answer_audio_url,
        updated_profile=updated_profile,
    )


@router.post("/quiz/generate", response_model=list[QuizQuestion])
def generate_quiz(req: QuizGenerateRequest, db: Session = Depends(get_db)) -> list[QuizQuestion]:
    if db.get(DocumentModel, req.doc_id) is None:
        raise HTTPException(status_code=404, detail=f"Document '{req.doc_id}' not found.")

    profile = get_or_create_profile(db, req.student_id)
    ai = get_ai_engine()
    return ai.generate_quiz(
        doc_id=req.doc_id,
        topic=req.topic,
        focus_concepts=profile.weak_topics,
        difficulty=profile.difficulty,
        num_questions=req.num_questions,
    )


@router.post("/quiz/submit", response_model=QuizSubmitResponse)
def submit_quiz(req: QuizSubmitRequest, db: Session = Depends(get_db)) -> QuizSubmitResponse:
    ai = get_ai_engine()
    eval_result = ai.evaluate_answer(
        question=req.question,
        student_answer=req.student_answer,
        doc_id=req.doc_id,
    )

    attempt = QuizAttemptModel(
        student_id=req.student_id,
        doc_id=req.doc_id,
        question_id=req.question.question_id,
        topic=req.question.topic,
        student_answer=req.student_answer,
        is_correct=eval_result.is_correct,
        score=eval_result.score,
        weak_concepts=eval_result.weak_concepts,
    )
    db.add(attempt)
    db.commit()

    updated_profile = apply_quiz_signal(db, req.student_id, req.question.topic, eval_result)
    return QuizSubmitResponse(evaluation=eval_result, updated_profile=updated_profile)


@router.get("/attempts/{student_id}")
def list_attempts(student_id: str, db: Session = Depends(get_db)) -> list[dict]:
    rows = (
        db.query(QuizAttemptModel)
        .filter(QuizAttemptModel.student_id == student_id)
        .order_by(QuizAttemptModel.created_at.desc())
        .limit(20)
        .all()
    )
    return [
        {
            "id": r.id,
            "doc_id": r.doc_id,
            "question_id": r.question_id,
            "topic": r.topic,
            "is_correct": r.is_correct,
            "score": r.score,
            "weak_concepts": r.weak_concepts,
        }
        for r in rows
    ]
