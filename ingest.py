"""PDF Extraction, Text Cleaning, Chunking, and pgvector Indexing (Kirti)."""

from __future__ import annotations

import io
import math
import re
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pypdf import PdfReader
from sqlalchemy import JSON, DateTime, Integer, String, Text, delete, text as sql_text
from sqlalchemy.orm import Mapped, Session, mapped_column
from sqlalchemy.types import TypeDecorator

from app.config import settings
from app.contracts import IngestResult
from app.db.database import Base, SessionLocal, engine as default_engine

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120
MIN_EXTRACTED_CHARS_PER_DOC = 20

MODEL_EMBEDDING_DIMENSIONS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}
DEFAULT_EMBEDDING_DIM = 1536


class EmptyPDFError(ValueError):
    """Raised when a PDF file is missing, unreadable, or has zero pages."""


class ScannedPDFError(ValueError):
    """Raised when a PDF appears to be scanned/image-only and OCR yields no text."""


class EmbeddingVectorType(TypeDecorator):
    """Stores embeddings as pgvector Vector(dim) on PostgreSQL and JSON on SQLite."""

    impl = JSON
    cache_ok = True

    def __init__(self, dim: int = DEFAULT_EMBEDDING_DIM) -> None:
        super().__init__()
        self.dim = dim

    def load_dialect_impl(self, dialect: Any) -> Any:
        if dialect.name == "postgresql":
            from pgvector.sqlalchemy import Vector

            return dialect.type_descriptor(Vector(self.dim))
        return dialect.type_descriptor(JSON())


class DocumentChunkModel(Base):
    """Vector-indexed textbook chunk with page metadata and owner isolation."""

    __tablename__ = "document_chunks"

    id: Mapped[str] = mapped_column(String(192), primary_key=True)
    owner_id: Mapped[str] = mapped_column(String(64), index=True)
    doc_id: Mapped[str] = mapped_column(String(64), index=True)
    chunk_id: Mapped[str] = mapped_column(String(128), index=True)
    page_number: Mapped[int] = mapped_column(Integer)
    chunk_index: Mapped[int] = mapped_column(Integer)
    heading: Mapped[str | None] = mapped_column(String(255), nullable=True)
    text: Mapped[str] = mapped_column(Text)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    embedding: Mapped[list[float]] = mapped_column(EmbeddingVectorType(DEFAULT_EMBEDDING_DIM))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


def get_expected_embedding_dim(model_name: str | None = None) -> int:
    """Return expected embedding vector dimension for the configured model."""
    resolved = model_name or settings.embedding_model
    return MODEL_EMBEDDING_DIMENSIONS.get(resolved, DEFAULT_EMBEDDING_DIM)


def _clean_page_text(raw_text: str) -> str:
    """Normalize line endings, collapse repeated whitespace, and strip empty lines."""
    if not raw_text:
        return ""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned_lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(cleaned_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


_NUMBERED_HEADING_RE = re.compile(r"^(\d+(\.\d+)*\.?\s+[A-Z][\w\s:\-–—,/()]+)$")
_PREFIX_HEADING_RE = re.compile(r"^(Chapter|Unit|Module|Section|Part|Topic)\s+[\w\d.:-]+", re.IGNORECASE)
_STOPWORDS = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to", "with"}


def _is_heading_line(line: str) -> bool:
    """Heuristically detect whether a cleaned line is a section/chapter heading."""
    candidate = line.strip()
    if len(candidate) < 3 or len(candidate) > 90:
        return False
    words = candidate.split()
    if len(words) > 12:
        return False
    if candidate.endswith((".", ",", ";", "?", "!")):
        return False
    if _NUMBERED_HEADING_RE.match(candidate) or _PREFIX_HEADING_RE.match(candidate):
        return True
    alpha_chars = [c for c in candidate if c.isalpha()]
    if len(alpha_chars) >= 3 and candidate.isupper():
        return True
    if 2 <= len(words) <= 8:
        content_words = [w for w in words if w.lower() not in _STOPWORDS]
        if content_words and all(w[0].isupper() for w in content_words if w[0].isalpha()):
            return True
    return False


def _extract_page_headings(cleaned_text: str) -> list[str]:
    """Return ordered list of unique headings detected on a page."""
    headings: list[str] = []
    seen: set[str] = set()
    for line in cleaned_text.splitlines():
        line = line.strip()
        if _is_heading_line(line) and line not in seen:
            seen.add(line)
            headings.append(line)
    return headings


def _ocr_page_with_tesseract(page: Any) -> str:
    """Best-effort OCR fallback for embedded images on a PDF page."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""

    texts: list[str] = []
    images = getattr(page, "images", None) or []
    for img_file in images:
        try:
            with Image.open(io.BytesIO(img_file.data)) as img:
                extracted = pytesseract.image_to_string(img)
                if extracted:
                    texts.append(extracted)
        except Exception:
            continue
    return "\n".join(texts)


def _ocr_pdf_with_pdf2image(file_path: str) -> dict[int, str]:
    """Best-effort full-page OCR fallback using pdf2image + pytesseract."""
    try:
        from pdf2image import convert_from_path
        import pytesseract
    except ImportError:
        return {}

    try:
        page_images = convert_from_path(file_path)
    except Exception:
        return {}

    results: dict[int, str] = {}
    for page_num, img in enumerate(page_images, start=1):
        try:
            extracted = pytesseract.image_to_string(img)
            if extracted:
                results[page_num] = extracted
        except Exception:
            continue
    return results


def extract_pages_from_pdf(
    file_path: str,
    ocr_fallback: Callable[[int, Any], str] | None = None,
) -> list[dict[str, Any]]:
    """Extract and clean text page-by-page from a PDF, with OCR fallback for scanned PDFs."""
    path = Path(file_path)
    if not path.is_file():
        raise EmptyPDFError(f"PDF file not found: {file_path}")

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise EmptyPDFError(f"Failed to open PDF '{file_path}': {exc}") from exc

    if len(reader.pages) == 0:
        raise EmptyPDFError("PDF contains no pages.")

    pages: list[dict[str, Any]] = []
    current_heading: str | None = None

    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = _clean_page_text(raw_text)
        if not cleaned:
            continue
        page_headings = _extract_page_headings(cleaned)
        if page_headings:
            current_heading = page_headings[0]
        pages.append(
            {
                "page_number": page_num,
                "text": cleaned,
                "heading": current_heading,
                "headings": page_headings,
                "extraction_method": "pypdf",
            }
        )

    total_chars = sum(len(p["text"]) for p in pages)
    if total_chars >= MIN_EXTRACTED_CHARS_PER_DOC:
        return pages

    # Fallback to OCR when pypdf yields no meaningful text (scanned / image-only PDF).
    ocr_pages: list[dict[str, Any]] = []
    pdf2img_texts = {} if ocr_fallback is not None else _ocr_pdf_with_pdf2image(str(path))

    for page_num, page in enumerate(reader.pages, start=1):
        if ocr_fallback is not None:
            raw_ocr = ocr_fallback(page_num, page) or ""
        else:
            raw_ocr = pdf2img_texts.get(page_num) or _ocr_page_with_tesseract(page)

        cleaned = _clean_page_text(raw_ocr)
        if not cleaned:
            continue
        page_headings = _extract_page_headings(cleaned)
        if page_headings:
            current_heading = page_headings[0]
        ocr_pages.append(
            {
                "page_number": page_num,
                "text": cleaned,
                "heading": current_heading,
                "headings": page_headings,
                "extraction_method": "ocr",
            }
        )

    if sum(len(p["text"]) for p in ocr_pages) < MIN_EXTRACTED_CHARS_PER_DOC:
        raise ScannedPDFError(
            "PDF appears to be scanned or image-only and contains no extractable text. "
            "OCR fallback did not produce usable text; provide a text-based PDF or configure Tesseract OCR."
        )

    return ocr_pages


def _find_split_point(text: str, start: int, max_end: int) -> int:
    """Choose a clean boundary near max_end without shrinking the chunk too aggressively."""
    if max_end >= len(text):
        return len(text)

    min_split = start + max((max_end - start) // 2, 1)
    window = text[min_split:max_end]

    for sep in ("\n\n", "\n", ". ", " "):
        idx = window.rfind(sep)
        if idx != -1:
            split_pos = min_split + idx + (len(sep) if sep != " " else 0)
            if split_pos > start:
                return split_pos
    return max_end


def _active_heading_for_slice(page_text: str, slice_start: int, default_heading: str | None) -> str | None:
    """Find the most recent heading appearing at or before slice_start on the page."""
    prefix = page_text[:slice_start]
    latest = default_heading
    for line in prefix.splitlines():
        stripped = line.strip()
        if _is_heading_line(stripped):
            latest = stripped
    # Also check if the slice itself starts with a heading.
    first_line = page_text[slice_start:].splitlines()[0].strip() if page_text[slice_start:] else ""
    if _is_heading_line(first_line):
        latest = first_line
    return latest


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    doc_id: str | None = None,
    owner_id: str | None = None,
) -> list[dict[str, Any]]:
    """Split cleaned page dicts into overlapping chunks with full metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and strictly less than chunk_size.")

    resolved_owner = (owner_id or "default").strip() or "default"
    chunks: list[dict[str, Any]] = []
    chunk_index = 0

    for page in pages:
        page_text = page["text"]
        page_number = int(page["page_number"])
        page_heading = page.get("heading")
        extraction_method = page.get("extraction_method", "pypdf")
        start = 0
        text_len = len(page_text)

        while start < text_len:
            max_end = min(start + chunk_size, text_len)
            end = _find_split_point(page_text, start, max_end)
            chunk_text = page_text[start:end].strip()

            if chunk_text:
                heading = _active_heading_for_slice(page_text, start, page_heading)
                chunk_id = f"{doc_id}:chunk_{chunk_index}" if doc_id else f"chunk_{chunk_index}"
                chunks.append(
                    {
                        "doc_id": doc_id,
                        "chunk_id": chunk_id,
                        "owner_id": resolved_owner,
                        "page_number": page_number,
                        "chunk_index": chunk_index,
                        "heading": heading,
                        "text": chunk_text,
                        "extraction_method": extraction_method,
                    }
                )
                chunk_index += 1

            if end >= text_len:
                break

            next_start = end - overlap
            if next_start <= start:
                next_start = end
            start = next_start

    return chunks


def extract_and_chunk_pdf(
    file_path: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    doc_id: str | None = None,
    owner_id: str | None = None,
    ocr_fallback: Callable[[int, Any], str] | None = None,
) -> list[dict[str, Any]]:
    """Extract text page-by-page with pypdf (with OCR fallback), clean, and chunk."""
    pages = extract_pages_from_pdf(file_path, ocr_fallback=ocr_fallback)
    return chunk_pages(
        pages,
        chunk_size=chunk_size,
        overlap=overlap,
        doc_id=doc_id,
        owner_id=owner_id,
    )


def generate_embeddings(
    texts: list[str],
    model: str | None = None,
    api_key: str | None = None,
    batch_size: int = 64,
) -> list[list[float]]:
    """Generate embeddings for chunk texts using the configured OpenAI embedding model."""
    if not texts:
        return []

    resolved_key = api_key or settings.openai_api_key
    if not resolved_key:
        raise ValueError("OPENAI_API_KEY is not configured; cannot generate embeddings.")

    resolved_model = model or settings.embedding_model
    from openai import OpenAI

    client = OpenAI(api_key=resolved_key)
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(model=resolved_model, input=batch)
        sorted_items = sorted(response.data, key=lambda item: item.index)
        all_embeddings.extend(list(item.embedding) for item in sorted_items)

    return all_embeddings


def verify_embedding_dimensions(
    embeddings: list[list[float]],
    expected_dim: int | None = None,
) -> None:
    """Ensure every embedding vector is non-empty, finite, and matches the pgvector column dimension."""
    target_dim = expected_dim if expected_dim is not None else get_expected_embedding_dim()
    for idx, vector in enumerate(embeddings):
        if len(vector) != target_dim:
            raise ValueError(
                f"Embedding dimension mismatch at chunk {idx}: expected {target_dim}, got {len(vector)}."
            )
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vector):
            raise ValueError(f"Embedding at chunk {idx} contains non-finite values.")


def ensure_chunk_store(db_engine: Any = None) -> None:
    """Create pgvector extension (on PostgreSQL) and ensure document_chunks table exists."""
    target_engine = db_engine or default_engine
    if target_engine.dialect.name == "postgresql":
        with target_engine.begin() as conn:
            conn.execute(sql_text("CREATE EXTENSION IF NOT EXISTS vector"))
    DocumentChunkModel.__table__.create(bind=target_engine, checkfirst=True)


def _extract_topics_from_chunks(chunks: list[dict[str, Any]], max_topics: int = 10) -> list[str]:
    """Collect unique, reliably detected headings as document topics."""
    topics: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        heading = (chunk.get("heading") or "").strip()
        if heading and heading not in seen:
            seen.add(heading)
            topics.append(heading)
            if len(topics) >= max_topics:
                break
    return topics


def index_chunks_in_pgvector(
    doc_id: str,
    chunks: list[dict[str, Any]],
    owner_id: str | None = None,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    session: Session | None = None,
    expected_dim: int | None = None,
) -> IngestResult:
    """Generate embeddings, verify dimensions, and idempotently persist chunks in pgvector."""
    if not doc_id or not doc_id.strip():
        raise ValueError("doc_id must be a non-empty string.")
    if not chunks:
        raise ValueError("chunks must not be empty.")

    normalized_chunks: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunks):
        chunk_owner = (owner_id or chunk.get("owner_id") or "default").strip() or "default"
        chunk_idx = int(chunk.get("chunk_index", idx))
        page_num = int(chunk.get("page_number", 1))
        chunk_text = (chunk.get("text") or "").strip()
        if not chunk_text:
            continue
        normalized_chunks.append(
            {
                "doc_id": doc_id,
                "owner_id": chunk_owner,
                "chunk_index": chunk_idx,
                "chunk_id": f"{doc_id}:chunk_{chunk_idx}",
                "page_number": page_num,
                "heading": chunk.get("heading"),
                "text": chunk_text,
                "extraction_method": chunk.get("extraction_method", "pypdf"),
            }
        )

    if not normalized_chunks:
        raise ValueError("No non-empty chunks to index.")

    texts = [c["text"] for c in normalized_chunks]
    embeddings = embed_fn(texts) if embed_fn is not None else generate_embeddings(texts)
    if len(embeddings) != len(normalized_chunks):
        raise ValueError(
            f"Embedding count mismatch: got {len(embeddings)} vectors for {len(normalized_chunks)} chunks."
        )
    verify_embedding_dimensions(embeddings, expected_dim=expected_dim)

    owns_session = session is None
    db = session or SessionLocal()
    try:
        ensure_chunk_store(db.get_bind())

        # Group by owner_id so re-indexing replaces only this owner's chunks for doc_id.
        owners = {c["owner_id"] for c in normalized_chunks}
        for chunk_owner in owners:
            db.execute(
                delete(DocumentChunkModel).where(
                    DocumentChunkModel.doc_id == doc_id,
                    DocumentChunkModel.owner_id == chunk_owner,
                )
            )

        rows = [
            DocumentChunkModel(
                id=f"{c['owner_id']}:{c['doc_id']}:chunk_{c['chunk_index']}",
                owner_id=c["owner_id"],
                doc_id=c["doc_id"],
                chunk_id=c["chunk_id"],
                page_number=c["page_number"],
                chunk_index=c["chunk_index"],
                heading=c["heading"],
                text=c["text"],
                metadata_json={
                    "doc_id": c["doc_id"],
                    "chunk_id": c["chunk_id"],
                    "owner_id": c["owner_id"],
                    "page_number": c["page_number"],
                    "chunk_index": c["chunk_index"],
                    "heading": c["heading"],
                    "extraction_method": c["extraction_method"],
                },
                embedding=vector,
            )
            for c, vector in zip(normalized_chunks, embeddings)
        ]
        db.add_all(rows)
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        if owns_session:
            db.close()

    topics = _extract_topics_from_chunks(normalized_chunks)
    return IngestResult(
        doc_id=doc_id,
        chunk_count=len(normalized_chunks),
        topics=topics,
        status="indexed",
    )
