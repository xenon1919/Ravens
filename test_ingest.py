"""Unit and integration tests for Phase 1 PDF ingestion & pgvector indexing."""

from __future__ import annotations

from pathlib import Path

import pytest
from pypdf import PdfWriter
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from ai_engine.ingest import (
    DEFAULT_EMBEDDING_DIM,
    DocumentChunkModel,
    EmptyPDFError,
    ScannedPDFError,
    ensure_chunk_store,
    extract_and_chunk_pdf,
    index_chunks_in_pgvector,
)


def _create_text_pdf(path: Path, pages: list[list[str]]) -> Path:
    """Create a multi-page PDF with reportlab from a list of page line lists."""
    c = canvas.Canvas(str(path), pagesize=letter)
    for lines in pages:
        y = 750
        for line in lines:
            c.drawString(72, y, line)
            y -= 18
        c.showPage()
    c.save()
    return path


def _create_blank_pdf(path: Path, num_pages: int = 1) -> Path:
    """Create a PDF with blank/image-only pages (no extractable text)."""
    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=612, height=792)
    with path.open("wb") as f:
        writer.write(f)
    return path


def _make_fake_embedder(dim: int = DEFAULT_EMBEDDING_DIM):
    def _embed(texts: list[str]) -> list[list[float]]:
        return [[float((i + 1) % 7) / 10.0] * dim for i, _ in enumerate(texts)]

    return _embed


@pytest.fixture()
def db_session(tmp_path: Path):
    db_url = f"sqlite:///{(tmp_path / 'test_ingest.db').as_posix()}"
    engine = create_engine(db_url, connect_args={"check_same_thread": False}, future=True)
    ensure_chunk_store(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    session = Session()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def test_valid_pdf_preserves_pages_headings_and_cleans_whitespace(tmp_path: Path):
    pdf_path = _create_text_pdf(
        tmp_path / "biology.pdf",
        [
            [
                "Chapter 1: Photosynthesis Overview",
                "Plants   capture    light   energy   in   chloroplasts.",
                "ATP and NADPH are produced during light-dependent reactions.",
            ],
            [],  # Empty page should be skipped without losing page 3's number
            [
                "1.2 Calvin Cycle",
                "Carbon fixation converts CO2 into organic sugars using ATP.",
            ],
        ],
    )

    chunks = extract_and_chunk_pdf(str(pdf_path), doc_id="doc_bio", owner_id="user_kirti")
    assert len(chunks) == 2

    assert chunks[0]["page_number"] == 1
    assert chunks[0]["heading"] == "Chapter 1: Photosynthesis Overview"
    assert "   " not in chunks[0]["text"]
    assert chunks[0]["doc_id"] == "doc_bio"
    assert chunks[0]["owner_id"] == "user_kirti"
    assert chunks[0]["chunk_id"] == "doc_bio:chunk_0"
    assert chunks[0]["chunk_index"] == 0

    assert chunks[1]["page_number"] == 3
    assert chunks[1]["heading"] == "1.2 Calvin Cycle"
    assert chunks[1]["chunk_id"] == "doc_bio:chunk_1"
    assert chunks[1]["chunk_index"] == 1


def test_empty_and_scanned_pdf_errors_and_ocr_fallback(tmp_path: Path):
    # 1. Missing file
    with pytest.raises(EmptyPDFError):
        extract_and_chunk_pdf(str(tmp_path / "missing.pdf"))

    # 2. Zero-page PDF
    zero_page_pdf = _create_blank_pdf(tmp_path / "zero.pdf", num_pages=0)
    with pytest.raises(EmptyPDFError, match="no pages"):
        extract_and_chunk_pdf(str(zero_page_pdf))

    # 3. Scanned / blank PDF with no OCR text -> clear ScannedPDFError
    scanned_pdf = _create_blank_pdf(tmp_path / "scanned.pdf", num_pages=2)
    with pytest.raises(ScannedPDFError, match="scanned or image-only"):
        extract_and_chunk_pdf(str(scanned_pdf), ocr_fallback=lambda _p, _page: "")

    # 4. Scanned PDF rescued by OCR fallback
    ocr_chunks = extract_and_chunk_pdf(
        str(scanned_pdf),
        doc_id="doc_ocr",
        owner_id="user_kirti",
        ocr_fallback=lambda page_num, _page: (
            f"Chapter {page_num}: Scanned Notes\n"
            "This text was recovered via OCR fallback for testing."
        ),
    )
    assert len(ocr_chunks) == 2
    assert all(c["extraction_method"] == "ocr" for c in ocr_chunks)
    assert ocr_chunks[0]["page_number"] == 1
    assert ocr_chunks[1]["page_number"] == 2


def test_chunk_overlap_and_size_bounds(tmp_path: Path):
    sentence = "Photosynthesis converts solar energy into chemical energy in plant cells. "
    long_lines = [sentence * 2 for _ in range(18)]  # ~2500+ chars on one page
    pdf_path = _create_text_pdf(tmp_path / "long.pdf", [long_lines])

    chunks = extract_and_chunk_pdf(str(pdf_path), chunk_size=800, overlap=120, doc_id="doc_long")
    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk["text"]) <= 800

    # Consecutive chunks from the same page must share overlapping text
    tail = chunks[0]["text"][-60:]
    assert tail in chunks[1]["text"]

    with pytest.raises(ValueError):
        extract_and_chunk_pdf(str(pdf_path), chunk_size=100, overlap=100)


def test_vector_dimension_verification(db_session, tmp_path: Path):
    pdf_path = _create_text_pdf(
        tmp_path / "dim.pdf",
        [["Chapter 1: Cell Biology", "Mitochondria generate ATP through oxidative phosphorylation."]],
    )
    chunks = extract_and_chunk_pdf(str(pdf_path), doc_id="doc_dim", owner_id="user_1")

    wrong_dim_embedder = _make_fake_embedder(dim=DEFAULT_EMBEDDING_DIM - 1)
    with pytest.raises(ValueError, match="dimension mismatch"):
        index_chunks_in_pgvector(
            doc_id="doc_dim",
            chunks=chunks,
            owner_id="user_1",
            embed_fn=wrong_dim_embedder,
            session=db_session,
        )

    # Ensure nothing was persisted on failure
    rows = db_session.execute(select(DocumentChunkModel)).scalars().all()
    assert rows == []


def test_reindexing_is_idempotent_and_removes_stale_chunks(db_session):
    initial_chunks = [
        {"page_number": 1, "chunk_index": i, "heading": "Chapter 1: Optics", "text": f"Chunk {i} content."}
        for i in range(4)
    ]
    res1 = index_chunks_in_pgvector(
        doc_id="doc_reidx",
        chunks=initial_chunks,
        owner_id="user_1",
        embed_fn=_make_fake_embedder(),
        session=db_session,
    )
    assert res1.chunk_count == 4
    assert res1.topics == ["Chapter 1: Optics"]
    assert res1.status == "indexed"

    # Re-index same doc_id + owner_id with fewer chunks -> no duplicates, no stale trailing chunks
    updated_chunks = [
        {"page_number": 1, "chunk_index": i, "heading": "Chapter 1: Optics", "text": f"Updated {i}."}
        for i in range(2)
    ]
    res2 = index_chunks_in_pgvector(
        doc_id="doc_reidx",
        chunks=updated_chunks,
        owner_id="user_1",
        embed_fn=_make_fake_embedder(),
        session=db_session,
    )
    assert res2.chunk_count == 2

    rows = (
        db_session.execute(
            select(DocumentChunkModel).where(
                DocumentChunkModel.doc_id == "doc_reidx",
                DocumentChunkModel.owner_id == "user_1",
            )
        )
        .scalars()
        .all()
    )
    assert len(rows) == 2
    assert [r.text for r in sorted(rows, key=lambda r: r.chunk_index)] == ["Updated 0.", "Updated 1."]


def test_cross_user_isolation(db_session):
    chunks_a = [{"page_number": 1, "chunk_index": 0, "heading": "Topic A", "text": "User A private notes."}]
    chunks_b = [{"page_number": 1, "chunk_index": 0, "heading": "Topic B", "text": "User B private notes."}]

    index_chunks_in_pgvector(
        doc_id="shared_doc",
        chunks=chunks_a,
        owner_id="user_a",
        embed_fn=_make_fake_embedder(),
        session=db_session,
    )
    index_chunks_in_pgvector(
        doc_id="shared_doc",
        chunks=chunks_b,
        owner_id="user_b",
        embed_fn=_make_fake_embedder(),
        session=db_session,
    )

    rows_a = (
        db_session.execute(
            select(DocumentChunkModel).where(
                DocumentChunkModel.doc_id == "shared_doc",
                DocumentChunkModel.owner_id == "user_a",
            )
        )
        .scalars()
        .all()
    )
    rows_b = (
        db_session.execute(
            select(DocumentChunkModel).where(
                DocumentChunkModel.doc_id == "shared_doc",
                DocumentChunkModel.owner_id == "user_b",
            )
        )
        .scalars()
        .all()
    )

    assert len(rows_a) == 1
    assert rows_a[0].text == "User A private notes."
    assert len(rows_b) == 1
    assert rows_b[0].text == "User B private notes."
