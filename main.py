from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

import config
from custom_types import (
    ChatRequest,
    ChatResponse,
    DeleteResponse,
    DocumentInfo,
    HealthResponse,
    SessionHistoryResponse,
    SessionSummary,
    UploadResponse,
)
from rag_service import RAGService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="FUN-RAG Document Chatbot API",
    description=(
        "Upload PDF/TXT documents, index them into FAISS using BGE embeddings, "
        "and chat with conversation history powered by Groq LLM."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_rag_service() -> RAGService:
    return RAGService()


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(service: RAGService = Depends(get_rag_service)):
    return service.health()


@app.post("/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_document(
    file: UploadFile = File(...),
    replace: bool = Query(True, description="Replace existing chunks if same filename exists"),
    service: RAGService = Depends(get_rag_service),
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")

    safe_filename = Path(file.filename).name
    ext = Path(safe_filename).suffix.lower()
    if ext not in config.ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(config.ALLOWED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed types: {allowed}",
        )

    raw_bytes = await file.read()
    max_bytes = config.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {config.MAX_UPLOAD_SIZE_MB} MB.",
        )

    config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    saved_path = config.UPLOADS_DIR / safe_filename
    saved_path.write_bytes(raw_bytes)

    try:
        return service.ingest_document(
            file_path=saved_path, source_id=safe_filename, replace=replace
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to ingest document '%s'", safe_filename)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc


@app.get("/documents", response_model=list[DocumentInfo], tags=["Documents"])
def list_documents(service: RAGService = Depends(get_rag_service)):
    return service.list_documents()


@app.delete("/documents/{source_id}", response_model=DeleteResponse, tags=["Documents"])
def delete_document(source_id: str, service: RAGService = Depends(get_rag_service)):
    if "/" in source_id or "\\" in source_id or source_id in (".", ".."):
        raise HTTPException(status_code=400, detail="Invalid document identifier.")

    deleted_chunks = service.delete_document(source_id)
    if deleted_chunks == 0:
        raise HTTPException(
            status_code=404, detail=f"Document '{source_id}' not found."
        )
    return DeleteResponse(
        deleted=True,
        message=f"Deleted '{source_id}' ({deleted_chunks} chunks removed).",
    )


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
def chat(request: ChatRequest, service: RAGService = Depends(get_rag_service)):
    try:
        return service.chat(
            question=request.question,
            session_id=request.session_id,
            top_k=request.top_k,
            source_ids=request.source_ids,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Chat request failed")
        raise HTTPException(status_code=500, detail=f"Chat failed: {exc}") from exc


@app.get("/sessions", response_model=list[SessionSummary], tags=["History"])
def list_sessions(service: RAGService = Depends(get_rag_service)):
    return service.list_sessions()


@app.get("/history/{session_id}", response_model=SessionHistoryResponse, tags=["History"])
def get_history(session_id: str, service: RAGService = Depends(get_rag_service)):
    messages = service.get_history(session_id)
    return SessionHistoryResponse(session_id=session_id, messages=messages)


@app.delete("/history/{session_id}", response_model=DeleteResponse, tags=["History"])
def delete_history(session_id: str, service: RAGService = Depends(get_rag_service)):
    deleted = service.delete_session(session_id)
    if not deleted:
        raise HTTPException(
            status_code=404, detail=f"Session '{session_id}' not found."
        )
    return DeleteResponse(
        deleted=True, message=f"Deleted session '{session_id}'."
    )
