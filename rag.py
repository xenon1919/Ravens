"""RAG Retrieval, Grounded Q&A, and Main AI Engine Facade (Kirti)."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.contracts import (
    DialogueTurn,
    EvalResult,
    IngestResult,
    QAResponse,
    QuizQuestion,
    StudentProfile,
)
from app.db.database import SessionLocal
from ai_engine.dialogue import build_two_host_dialogue
from ai_engine.evals import evaluate_quiz_answer, generate_grounded_quiz, score_faithfulness
from ai_engine.ingest import (
    DocumentChunkModel,
    ensure_chunk_store,
    extract_and_chunk_pdf,
    generate_embeddings,
    get_expected_embedding_dim,
    index_chunks_in_pgvector,
    verify_embedding_dimensions,
)

DEFAULT_TOP_K = 5
DEFAULT_MIN_SIMILARITY = 0.30
DEFAULT_MAX_CONTEXT_TOKENS = 2400
NOT_FOUND_MESSAGE = "Not found in this material."


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def _estimate_tokens(text: str) -> int:
    """Approximate token count (~4 chars/token) without requiring external tokenizers."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def deduplicate_passages(passages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicate chunks by chunk_id or normalized text, keeping highest similarity."""
    ordered = sorted(passages, key=lambda p: float(p.get("similarity", 0.0)), reverse=True)
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    unique: list[dict[str, Any]] = []

    for passage in ordered:
        chunk_id = str(passage.get("chunk_id") or "")
        norm_text = re.sub(r"\s+", " ", str(passage.get("text") or "").strip().lower())
        if not norm_text:
            continue
        if (chunk_id and chunk_id in seen_ids) or norm_text in seen_texts:
            continue
        if chunk_id:
            seen_ids.add(chunk_id)
        seen_texts.add(norm_text)
        unique.append(passage)

    return unique


def build_context_within_budget(
    passages: list[dict[str, Any]],
    max_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
) -> tuple[str, list[dict[str, Any]]]:
    """Deduplicate passages and pack formatted context within the LLM token budget."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be greater than 0.")

    deduped = deduplicate_passages(passages)
    selected: list[dict[str, Any]] = []
    blocks: list[str] = []
    used_tokens = 0

    for passage in deduped:
        heading = f" | Heading: {passage['heading']}" if passage.get("heading") else ""
        block = (
            f"[{passage['chunk_id']} | Page {passage['page_number']}{heading} "
            f"| Similarity {passage['similarity']:.3f}]\n{passage['text']}"
        )
        block_tokens = _estimate_tokens(block)
        if selected and used_tokens + block_tokens > max_tokens:
            break
        if not selected and block_tokens > max_tokens:
            # Truncate oversized first passage to respect strict token budget.
            char_budget = max_tokens * 4
            block = block[:char_budget].rstrip()
            block_tokens = _estimate_tokens(block)
        blocks.append(block)
        selected.append(passage)
        used_tokens += block_tokens

    return "\n\n---\n\n".join(blocks), selected


def retrieve_passages(
    doc_id: str,
    query: str,
    top_k: int = DEFAULT_TOP_K,
    owner_id: str | None = None,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    session: Session | None = None,
    expected_dim: int | None = None,
) -> list[dict[str, Any]]:
    """Embed query and retrieve top-k grounded passages scoped by doc_id and owner_id."""
    if not doc_id or not doc_id.strip():
        raise ValueError("doc_id must be a non-empty string.")
    if not query or not query.strip():
        return []
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0.")

    resolved_owner = (owner_id or "default").strip() or "default"
    query_vectors = embed_fn([query.strip()]) if embed_fn is not None else generate_embeddings([query.strip()])
    if len(query_vectors) != 1:
        raise ValueError(f"Expected 1 query embedding, got {len(query_vectors)}.")
    verify_embedding_dimensions(query_vectors, expected_dim=expected_dim)
    query_vec = query_vectors[0]

    owns_session = session is None
    db = session or SessionLocal()
    try:
        bind = db.get_bind()
        ensure_chunk_store(bind)
        candidate_limit = max(top_k * 3, top_k)

        if bind.dialect.name == "postgresql":
            distance_expr = DocumentChunkModel.embedding.cosine_distance(query_vec)
            stmt = (
                select(DocumentChunkModel, (1.0 - distance_expr).label("similarity"))
                .where(
                    DocumentChunkModel.doc_id == doc_id,
                    DocumentChunkModel.owner_id == resolved_owner,
                )
                .order_by(distance_expr.asc())
                .limit(candidate_limit)
            )
            rows = db.execute(stmt).all()
            candidates = [
                {
                    "chunk_id": row.DocumentChunkModel.chunk_id,
                    "doc_id": row.DocumentChunkModel.doc_id,
                    "owner_id": row.DocumentChunkModel.owner_id,
                    "page_number": row.DocumentChunkModel.page_number,
                    "chunk_index": row.DocumentChunkModel.chunk_index,
                    "heading": row.DocumentChunkModel.heading,
                    "similarity": round(float(row.similarity), 4),
                    "text": row.DocumentChunkModel.text,
                }
                for row in rows
            ]
        else:
            stmt = select(DocumentChunkModel).where(
                DocumentChunkModel.doc_id == doc_id,
                DocumentChunkModel.owner_id == resolved_owner,
            )
            chunk_rows = db.execute(stmt).scalars().all()
            candidates = []
            for row in chunk_rows:
                sim = _cosine_similarity(query_vec, list(row.embedding))
                candidates.append(
                    {
                        "chunk_id": row.chunk_id,
                        "doc_id": row.doc_id,
                        "owner_id": row.owner_id,
                        "page_number": row.page_number,
                        "chunk_index": row.chunk_index,
                        "heading": row.heading,
                        "similarity": round(float(sim), 4),
                        "text": row.text,
                    }
                )
            candidates.sort(key=lambda item: item["similarity"], reverse=True)

        deduped = deduplicate_passages(candidates)
        filtered = [p for p in deduped if p["similarity"] >= min_similarity]
        return filtered[:top_k]
    finally:
        if owns_session:
            db.close()


def _generate_grounded_qa_with_llm(
    question_text: str,
    context_text: str,
    profile: StudentProfile,
) -> dict[str, Any]:
    """Call configured LLM to answer strictly from retrieved textbook context."""
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is not configured; cannot generate grounded Q&A.")

    from openai import OpenAI

    client = OpenAI(api_key=settings.openai_api_key)
    system_prompt = (
        "You are a grounded AI tutor for Ravens. Answer the student's question using ONLY the provided "
        "textbook passages. If the passages do not contain enough evidence to answer, set answer_text to "
        f"'{NOT_FOUND_MESSAGE}' and leave citations empty. "
        f"Respond in {profile.language}, with a {profile.tone} tone, at {profile.difficulty} difficulty. "
        "Return strict JSON with keys: answer_text (string), used_chunk_ids (list of strings), "
        "detected_struggle_topic (string or null)."
    )
    user_prompt = f"Question: {question_text}\n\nRetrieved Passages:\n{context_text}"

    response = client.chat.completions.create(
        model=settings.llm_model,
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    raw = response.choices[0].message.content or "{}"
    return json.loads(raw)


def compute_recall_at_k(retrieved_chunk_ids: list[str], relevant_chunk_ids: set[str], k: int) -> float:
    """Compute Recall@K for a single retrieval query."""
    if not relevant_chunk_ids:
        return 0.0
    top_k_ids = set(retrieved_chunk_ids[:k])
    return len(top_k_ids & relevant_chunk_ids) / len(relevant_chunk_ids)


def compute_mrr(ranked_results: list[tuple[list[str], set[str]]]) -> float:
    """Compute Mean Reciprocal Rank (MRR) across a list of (retrieved_ids, relevant_ids)."""
    if not ranked_results:
        return 0.0
    rr_sum = 0.0
    for retrieved_ids, relevant_ids in ranked_results:
        for rank, chunk_id in enumerate(retrieved_ids, start=1):
            if chunk_id in relevant_ids:
                rr_sum += 1.0 / rank
                break
    return rr_sum / len(ranked_results)


class RavensAIEngine:
    """Production AI engine implementing AIEngineProtocol (set USE_MOCK_AI=false to activate)."""

    def ingest_document(self, doc_id: str, file_path: str, owner_id: str | None = None) -> IngestResult:
        chunks = extract_and_chunk_pdf(file_path, doc_id=doc_id, owner_id=owner_id)
        return index_chunks_in_pgvector(doc_id, chunks, owner_id=owner_id)

    def generate_dialogue(
        self, doc_id: str, topic: str, profile: StudentProfile, owner_id: str | None = None
    ) -> list[DialogueTurn]:
        passages = retrieve_passages(
            doc_id,
            f"{topic} {' '.join(profile.weak_topics)}".strip(),
            top_k=6,
            owner_id=owner_id,
        )
        return build_two_host_dialogue(doc_id, topic, passages, profile)

    def answer_question(
        self,
        doc_id: str,
        question_text: str,
        profile: StudentProfile,
        owner_id: str | None = None,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
        max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        qa_llm_fn: Callable[[str, str, StudentProfile], dict[str, Any]] | None = None,
        faithfulness_fn: Callable[[str, list[dict[str, Any]]], float] | None = None,
        session: Session | None = None,
    ) -> QAResponse:
        """Retrieve passages, enforce evidence threshold, and generate a grounded answer."""
        cleaned_question = (question_text or "").strip()
        if len(cleaned_question) < 3:
            return QAResponse(
                answer_text="Could you please clarify your question so I can look it up in your material?",
                citations=[],
                detected_struggle_topic=None,
                faithfulness_score=1.0,
            )

        passages = retrieve_passages(
            doc_id=doc_id,
            query=cleaned_question,
            top_k=DEFAULT_TOP_K,
            owner_id=owner_id,
            min_similarity=min_similarity,
            embed_fn=embed_fn,
            session=session,
        )
        if not passages:
            return QAResponse(
                answer_text=NOT_FOUND_MESSAGE,
                citations=[],
                detected_struggle_topic=None,
                faithfulness_score=1.0,
            )

        context_text, selected_passages = build_context_within_budget(
            passages, max_tokens=max_context_tokens
        )
        llm_call = qa_llm_fn or _generate_grounded_qa_with_llm
        llm_result = llm_call(cleaned_question, context_text, profile)

        answer_text = (llm_result.get("answer_text") or "").strip() or NOT_FOUND_MESSAGE
        if answer_text.lower() == NOT_FOUND_MESSAGE.lower():
            return QAResponse(
                answer_text=NOT_FOUND_MESSAGE,
                citations=[],
                detected_struggle_topic=None,
                faithfulness_score=1.0,
            )

        passage_by_id = {p["chunk_id"]: p for p in selected_passages}
        used_ids = [cid for cid in llm_result.get("used_chunk_ids", []) if cid in passage_by_id]
        if not used_ids:
            used_ids = [p["chunk_id"] for p in selected_passages]

        citations = [
            f"{cid} (p. {passage_by_id[cid]['page_number']})"
            for cid in used_ids
        ]

        eval_faithfulness = faithfulness_fn or score_faithfulness
        faithfulness = eval_faithfulness(answer_text, selected_passages)

        return QAResponse(
            answer_text=answer_text,
            citations=citations,
            detected_struggle_topic=llm_result.get("detected_struggle_topic"),
            faithfulness_score=faithfulness,
        )

    def generate_quiz(
        self,
        doc_id: str,
        topic: str,
        focus_concepts: list[str],
        difficulty: str,
        num_questions: int = 3,
        owner_id: str | None = None,
    ) -> list[QuizQuestion]:
        passages = retrieve_passages(
            doc_id,
            f"{topic} {' '.join(focus_concepts)}".strip(),
            top_k=DEFAULT_TOP_K,
            owner_id=owner_id,
        )
        return generate_grounded_quiz(doc_id, topic, passages, difficulty, num_questions)

    def evaluate_answer(
        self,
        question: QuizQuestion,
        student_answer: str,
        doc_id: str,
        owner_id: str | None = None,
    ) -> EvalResult:
        passages = retrieve_passages(
            doc_id,
            question.question_text,
            top_k=3,
            owner_id=owner_id,
        )
        return evaluate_quiz_answer(question, student_answer, passages, doc_id=doc_id)
