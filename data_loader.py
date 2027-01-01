from __future__ import annotations

import logging
import re
import threading
import unicodedata
from pathlib import Path
from typing import Any

from llama_index.core.node_parser import SentenceSplitter
from llama_index.readers.file import PDFReader

import config
from custom_types import DocumentChunk

logger = logging.getLogger(__name__)

_model_lock = threading.Lock()
_embed_model: Any = None


def get_embed_model():
    """Lazy-load and cache the Hugging Face SentenceTransformer model."""
    global _embed_model
    if _embed_model is None:
        with _model_lock:
            if _embed_model is None:
                from sentence_transformers import SentenceTransformer

                logger.info("Loading embedding model: %s", config.EMBEDDING_MODEL)
                _embed_model = SentenceTransformer(config.EMBEDDING_MODEL)
    return _embed_model


def clean_text(text: str) -> str:
    """Normalize and preprocess extracted document text before chunking."""
    if not text:
        return ""

    # Normalize Unicode compatibility forms (e.g., ligatures like fi/fl)
    text = unicodedata.normalize("NFKC", text)

    # Remove null bytes and non-printable control chars (keep newline and tab)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # Standardize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Join words split across line breaks with hyphens (e.g., "full-\nsleeve" -> "full-sleeve")
    text = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", text)

    # Collapse repeated horizontal whitespace per line and strip line edges
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Collapse 3+ consecutive newlines into a single paragraph break
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def _decode_text_bytes(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def _parse_page_number(metadata: dict[str, Any] | None) -> int | None:
    if not metadata:
        return None
    for key in ("page_label", "page", "page_number"):
        val = metadata.get(key)
        if val is None:
            continue
        try:
            return int(str(val).strip())
        except ValueError:
            continue
    return None


def load_document_sections(path: str | Path) -> tuple[list[tuple[int | None, str]], str]:
    """Extract and clean text sections from a PDF or TXT document.

    Returns (sections, file_type) where each section is (page_number_or_None, cleaned_text).
    """
    file_path = Path(path)
    ext = file_path.suffix.lower()

    if ext not in config.ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(config.ALLOWED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{ext}'. Allowed types: {allowed}")

    if not file_path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    sections: list[tuple[int | None, str]] = []

    if ext == ".pdf":
        docs = PDFReader().load_data(file=file_path)
        for idx, doc in enumerate(docs, start=1):
            raw_text = getattr(doc, "text", "") or ""
            cleaned = clean_text(raw_text)
            if cleaned:
                page_num = _parse_page_number(getattr(doc, "metadata", None)) or idx
                sections.append((page_num, cleaned))
        return sections, "pdf"

    # .txt
    raw_bytes = file_path.read_bytes()
    cleaned = clean_text(_decode_text_bytes(raw_bytes))
    if cleaned:
        sections.append((None, cleaned))
    return sections, "txt"


def load_and_chunk_document(
    path: str | Path,
    source_id: str | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> tuple[list[DocumentChunk], int | None, str]:
    """Load, preprocess, and split a PDF or TXT file into DocumentChunks.

    Returns (chunks, pages_processed, file_type).
    """
    file_path = Path(path)
    effective_source_id = source_id or file_path.name
    sections, file_type = load_document_sections(file_path)

    splitter = SentenceSplitter(
        chunk_size=chunk_size or config.CHUNK_SIZE,
        chunk_overlap=chunk_overlap or config.CHUNK_OVERLAP,
    )

    chunks: list[DocumentChunk] = []
    chunk_idx = 0
    for page_num, text in sections:
        for piece in splitter.split_text(text):
            piece = piece.strip()
            if not piece:
                continue
            chunks.append(
                DocumentChunk(
                    text=piece,
                    source_id=effective_source_id,
                    file_type=file_type,
                    chunk_index=chunk_idx,
                    page=page_num,
                )
            )
            chunk_idx += 1

    pages_processed = len(sections) if file_type == "pdf" else None
    return chunks, pages_processed, file_type


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate normalized embeddings for document chunks."""
    if not texts:
        return []
    model = get_embed_model()
    embeddings = model.encode(texts, normalize_embeddings=True)
    return embeddings.tolist()


def embed_query(query: str) -> list[float]:
    """Generate a normalized embedding for a search query (with BGE instruction)."""
    query_text = query.strip()
    if "bge" in config.EMBEDDING_MODEL.lower():
        query_text = f"{config.BGE_QUERY_INSTRUCTION}{query_text}"
    model = get_embed_model()
    embedding = model.encode([query_text], normalize_embeddings=True)[0]
    return embedding.tolist()
