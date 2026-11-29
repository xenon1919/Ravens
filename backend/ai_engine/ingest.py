"""PDF Extraction, Text Cleaning, Chunking, and pgvector Indexing (Kirti)."""

from app.contracts import IngestResult


def extract_and_chunk_pdf(file_path: str, chunk_size: int = 800, overlap: int = 120) -> list[dict]:
    """TODO (Kirti): Extract text with pypdf/pdfplumber, clean headers/footers, and chunk."""
    raise NotImplementedError("Implement PDF extraction and chunking here.")


def index_chunks_in_pgvector(doc_id: str, chunks: list[dict]) -> IngestResult:
    """TODO (Kirti): Generate embeddings and upsert into PostgreSQL + pgvector."""
    raise NotImplementedError("Implement embedding & pgvector storage here.")
