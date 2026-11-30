"""Unit and retrieval-quality tests for Phase 2 RAG pipeline (backend/ai_engine/rag.py)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.contracts import QAResponse, StudentProfile
from ai_engine.evals import score_faithfulness
from ai_engine.ingest import DEFAULT_EMBEDDING_DIM, ensure_chunk_store, index_chunks_in_pgvector
from ai_engine.rag import (
    NOT_FOUND_MESSAGE,
    RavensAIEngine,
    build_context_within_budget,
    compute_mrr,
    compute_recall_at_k,
    deduplicate_passages,
    retrieve_passages,
)

TOPIC_AXES: dict[str, tuple[int, ...]] = {
    "photosynthesis": (0, 1),
    "chloroplast": (0, 1),
    "calvin": (2, 3),
    "fixation": (2, 3),
    "atp": (4, 5),
    "mitochondria": (4, 5),
    "osmosis": (6, 7),
    "membrane": (6, 7),
    "dna": (8, 9),
    "replication": (8, 9),
    "enzyme": (10, 11),
    "catalyst": (10, 11),
    "newton": (12, 13),
    "gravity": (12, 13),
    "quantum": (14, 15),
    "chromodynamics": (14, 15),
}


def _semantic_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic keyword-axis embedder with normalized 1536-dim vectors."""
    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * DEFAULT_EMBEDDING_DIM
        lowered = text.lower()
        for keyword, dims in TOPIC_AXES.items():
            if keyword in lowered:
                for d in dims:
                    vec[d] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        else:
            vec[100] = 1.0
        vectors.append(vec)
    return vectors


@pytest.fixture()
def db_session(tmp_path: Path):
    db_url = f"sqlite:///{(tmp_path / 'test_rag.db').as_posix()}"
    engine = create_engine(db_url, connect_args={"check_same_thread": False}, future=True)
    ensure_chunk_store(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    session = Session()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _seed_biology_corpus(session, doc_id: str = "doc_bio", owner_id: str = "user_kirti") -> None:
    chunks = [
        {"page_number": 1, "chunk_index": 0, "heading": "Photosynthesis", "text": "Photosynthesis occurs in the chloroplast of plant cells."},
        {"page_number": 2, "chunk_index": 1, "heading": "Calvin Cycle", "text": "The Calvin cycle drives carbon fixation in the stroma."},
        {"page_number": 3, "chunk_index": 2, "heading": "Cellular Respiration", "text": "Mitochondria synthesize ATP through oxidative phosphorylation."},
        {"page_number": 4, "chunk_index": 3, "heading": "Osmosis", "text": "Osmosis is water movement across a semipermeable membrane."},
        {"page_number": 5, "chunk_index": 4, "heading": "DNA Replication", "text": "DNA replication is semiconservative and uses DNA polymerase."},
        {"page_number": 6, "chunk_index": 5, "heading": "Enzymes", "text": "An enzyme acts as a biological catalyst lowering activation energy."},
        {"page_number": 7, "chunk_index": 6, "heading": "Light Reactions", "text": "Chloroplast thylakoids convert light during photosynthesis into ATP."},
        {"page_number": 8, "chunk_index": 7, "heading": "Membrane Transport", "text": "Membrane proteins regulate selective transport and osmosis."},
    ]
    index_chunks_in_pgvector(
        doc_id=doc_id,
        chunks=chunks,
        owner_id=owner_id,
        embed_fn=_semantic_embed,
        session=session,
    )


def test_known_answer_retrieval_returns_metadata_and_scores(db_session):
    _seed_biology_corpus(db_session)

    passages = retrieve_passages(
        doc_id="doc_bio",
        query="Where does the Calvin cycle perform carbon fixation?",
        top_k=5,
        owner_id="user_kirti",
        embed_fn=_semantic_embed,
        session=db_session,
    )

    assert len(passages) >= 1
    top = passages[0]
    assert top["chunk_id"] == "doc_bio:chunk_1"
    assert top["page_number"] == 2
    assert top["similarity"] >= 0.99
    assert "Calvin cycle" in top["text"]


def test_unrelated_query_triggers_evidence_threshold_and_not_found(db_session):
    _seed_biology_corpus(db_session)

    passages = retrieve_passages(
        doc_id="doc_bio",
        query="Explain quantum chromodynamics and quark confinement",
        top_k=5,
        owner_id="user_kirti",
        embed_fn=_semantic_embed,
        session=db_session,
    )
    assert passages == []

    engine = RavensAIEngine()
    called = False

    def _fail_if_called(*_args, **_kwargs):
        nonlocal called
        called = True
        return {}

    qa = engine.answer_question(
        doc_id="doc_bio",
        question_text="Explain quantum chromodynamics and quark confinement",
        profile=StudentProfile(student_id="user_kirti"),
        owner_id="user_kirti",
        embed_fn=_semantic_embed,
        qa_llm_fn=_fail_if_called,
        session=db_session,
    )
    assert qa.answer_text == NOT_FOUND_MESSAGE
    assert qa.citations == []
    assert called is False


def test_document_boundaries_and_user_isolation(db_session):
    _seed_biology_corpus(db_session, doc_id="doc_bio", owner_id="user_a")
    index_chunks_in_pgvector(
        doc_id="doc_physics",
        chunks=[{"page_number": 1, "chunk_index": 0, "heading": "Gravity", "text": "Newton described gravity as an attractive force."}],
        owner_id="user_a",
        embed_fn=_semantic_embed,
        session=db_session,
    )
    index_chunks_in_pgvector(
        doc_id="doc_bio",
        chunks=[{"page_number": 9, "chunk_index": 0, "heading": "Secret", "text": "User B private newton gravity notes."}],
        owner_id="user_b",
        embed_fn=_semantic_embed,
        session=db_session,
    )

    # Document boundary: querying doc_bio for gravity must not return doc_physics
    bio_gravity = retrieve_passages(
        doc_id="doc_bio",
        query="Newton gravity",
        owner_id="user_a",
        embed_fn=_semantic_embed,
        session=db_session,
    )
    assert bio_gravity == []

    # User isolation: user_a querying doc_bio must not see user_b's chunks
    user_a_res = retrieve_passages(
        doc_id="doc_bio",
        query="Newton gravity",
        owner_id="user_a",
        embed_fn=_semantic_embed,
        session=db_session,
    )
    assert user_a_res == []

    user_b_res = retrieve_passages(
        doc_id="doc_bio",
        query="Newton gravity",
        owner_id="user_b",
        embed_fn=_semantic_embed,
        session=db_session,
    )
    assert len(user_b_res) == 1
    assert user_b_res[0]["owner_id"] == "user_b"


def test_deduplication_and_token_budget():
    passages = [
        {"chunk_id": "doc:chunk_0", "page_number": 1, "heading": "A", "similarity": 0.92, "text": "Repeated   text here."},
        {"chunk_id": "doc:chunk_9", "page_number": 2, "heading": "A", "similarity": 0.80, "text": "Repeated text here."},
        {"chunk_id": "doc:chunk_1", "page_number": 3, "heading": "B", "similarity": 0.85, "text": "Second distinct passage " * 20},
    ]
    deduped = deduplicate_passages(passages)
    assert len(deduped) == 2
    assert deduped[0]["chunk_id"] == "doc:chunk_0"

    context, selected = build_context_within_budget(passages, max_tokens=40)
    assert len(selected) == 1
    assert "Repeated   text here." in context


def test_recall_at_k_and_mrr_comparison_across_k_3_5_8(db_session):
    _seed_biology_corpus(db_session)

    labelled_queries = [
        ("How does photosynthesis work in the chloroplast?", {"doc_bio:chunk_0", "doc_bio:chunk_6"}),
        ("What happens during the Calvin cycle?", {"doc_bio:chunk_1"}),
        ("How do mitochondria produce ATP?", {"doc_bio:chunk_2"}),
        ("Define osmosis across a membrane.", {"doc_bio:chunk_3", "doc_bio:chunk_7"}),
        ("How does DNA replication work?", {"doc_bio:chunk_4"}),
        ("What is the role of an enzyme catalyst?", {"doc_bio:chunk_5"}),
    ]

    metrics_by_k: dict[int, tuple[float, float]] = {}
    for k in (3, 5, 8):
        recalls: list[float] = []
        ranked: list[tuple[list[str], set[str]]] = []
        for query, relevant in labelled_queries:
            res = retrieve_passages(
                doc_id="doc_bio",
                query=query,
                top_k=k,
                owner_id="user_kirti",
                min_similarity=0.1,
                embed_fn=_semantic_embed,
                session=db_session,
            )
            retrieved_ids = [r["chunk_id"] for r in res]
            recalls.append(compute_recall_at_k(retrieved_ids, relevant, k))
            ranked.append((retrieved_ids, relevant))
        metrics_by_k[k] = (sum(recalls) / len(recalls), compute_mrr(ranked))

    recall_3, mrr_3 = metrics_by_k[3]
    recall_5, mrr_5 = metrics_by_k[5]
    recall_8, mrr_8 = metrics_by_k[8]

    assert recall_3 <= recall_5 <= recall_8
    assert recall_5 == 1.0
    assert mrr_5 >= 0.9
    assert mrr_3 == pytest.approx(mrr_5)
    assert mrr_8 == pytest.approx(mrr_5)


def test_grounded_qa_citations_struggle_topic_and_faithfulness(db_session):
    _seed_biology_corpus(db_session)
    engine = RavensAIEngine()

    def _fake_qa_llm(question: str, context: str, _profile: StudentProfile) -> dict:
        assert "Calvin cycle" in question
        assert "doc_bio:chunk_1" in context
        return {
            "answer_text": "The Calvin cycle drives carbon fixation in the stroma.",
            "used_chunk_ids": ["doc_bio:chunk_1", "doc_bio:hallucinated_id"],
            "detected_struggle_topic": "Calvin Cycle",
        }

    qa = engine.answer_question(
        doc_id="doc_bio",
        question_text="Where does the Calvin cycle perform carbon fixation?",
        profile=StudentProfile(student_id="user_kirti"),
        owner_id="user_kirti",
        embed_fn=_semantic_embed,
        qa_llm_fn=_fake_qa_llm,
        faithfulness_fn=lambda ans, ctx: score_faithfulness(
            ans, ctx, llm_fn=lambda _s, _u: '{"faithfulness_score": 0.96}'
        ),
        session=db_session,
    )

    assert isinstance(qa, QAResponse)
    assert "Calvin cycle" in qa.answer_text
    assert qa.citations == ["doc_bio:chunk_1 (p. 2)"]
    assert qa.detected_struggle_topic == "Calvin Cycle"
    assert qa.faithfulness_score == 0.96


def test_qa_clarification_on_ambiguous_question_and_llm_abstention(db_session):
    _seed_biology_corpus(db_session)
    engine = RavensAIEngine()

    clarify = engine.answer_question(
        doc_id="doc_bio",
        question_text="?",
        profile=StudentProfile(student_id="user_kirti"),
        owner_id="user_kirti",
        embed_fn=_semantic_embed,
        session=db_session,
    )
    assert "clarify" in clarify.answer_text.lower()
    assert clarify.citations == []

    abstain = engine.answer_question(
        doc_id="doc_bio",
        question_text="How does the Calvin cycle interact with dark matter?",
        profile=StudentProfile(student_id="user_kirti"),
        owner_id="user_kirti",
        embed_fn=_semantic_embed,
        qa_llm_fn=lambda _q, _c, _p: {
            "answer_text": NOT_FOUND_MESSAGE,
            "used_chunk_ids": [],
            "detected_struggle_topic": None,
        },
        session=db_session,
    )
    assert abstain.answer_text == NOT_FOUND_MESSAGE
    assert abstain.citations == []
    assert abstain.faithfulness_score == 1.0


def test_score_faithfulness_edge_cases():
    assert score_faithfulness("", [{"chunk_id": "c1", "text": "Some text"}]) == 0.0
    assert score_faithfulness("Some answer", []) == 0.0
    clamped = score_faithfulness(
        "Some answer",
        [{"chunk_id": "c1", "page_number": 1, "text": "Some answer"}],
        llm_fn=lambda _s, _u: '{"faithfulness_score": 1.4}',
    )
    assert clamped == 1.0
