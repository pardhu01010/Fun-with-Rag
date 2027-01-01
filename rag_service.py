from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

from groq import Groq

import config
from chat_history import ChatHistoryStore
from custom_types import (
    ChatResponse,
    DocumentInfo,
    HealthResponse,
    MessageRecord,
    RetrievedContext,
    SessionSummary,
    UploadResponse,
)
from data_loader import embed_query, embed_texts, load_and_chunk_document
from vector_db import FAISSStorage

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a helpful document-grounded AI assistant. "
    "Answer the user's question accurately using ONLY the provided document context. "
    "If the user asks about product details (e.g., color, size, sleeve style, price, availability), "
    "cite the exact details found in the context. "
    "If the answer cannot be found in the provided context, clearly say so instead of guessing. "
    "Use the conversation history only to resolve follow-up references."
)

REWRITE_PROMPT = (
    "Given the recent conversation history and a follow-up user question, rewrite the "
    "follow-up question into a concise standalone search query that captures all relevant "
    "entities and details (such as product names, colors, or attributes). "
    "If the question is already standalone, return it unchanged. "
    "Return ONLY the rewritten query text, with no quotes or explanation."
)


class RAGService:
    """Orchestrates document ingestion, history-aware retrieval, and Groq answer generation."""

    def __init__(
        self,
        vector_store: FAISSStorage | None = None,
        history_store: ChatHistoryStore | None = None,
        groq_client: Any | None = None,
        embed_texts_fn: Callable[[list[str]], list[list[float]]] = embed_texts,
        embed_query_fn: Callable[[str], list[float]] = embed_query,
    ):
        self.vector_store = vector_store or FAISSStorage()
        self.history_store = history_store or ChatHistoryStore()
        self.embed_texts_fn = embed_texts_fn
        self.embed_query_fn = embed_query_fn
        self._groq_client = groq_client

    @property
    def groq_client(self) -> Any:
        if self._groq_client is None:
            if not config.GROQ_API_KEY:
                raise RuntimeError(
                    "GROQ_API_KEY is not set. Add it to your .env file before calling /chat."
                )
            self._groq_client = Groq(api_key=config.GROQ_API_KEY)
        return self._groq_client

    def groq_configured(self) -> bool:
        return self._groq_client is not None or bool(config.GROQ_API_KEY)

    def health(self) -> HealthResponse:
        docs = self.vector_store.list_documents()
        return HealthResponse(
            status="ok",
            vector_store="faiss",
            collection=self.vector_store.index_name,
            document_count=len(docs),
            chunk_count=self.vector_store.count(),
            llm_model=config.GROQ_MODEL,
            embedding_model=config.EMBEDDING_MODEL,
            groq_configured=self.groq_configured(),
        )

    def ingest_document(
        self,
        file_path: Path,
        source_id: str | None = None,
        replace: bool = True,
    ) -> UploadResponse:
        effective_source_id = source_id or file_path.name
        chunks, pages_processed, file_type = load_and_chunk_document(
            path=file_path, source_id=effective_source_id
        )

        if not chunks:
            raise ValueError(
                f"No readable text could be extracted from '{effective_source_id}'."
            )

        if replace:
            removed = self.vector_store.delete_document(effective_source_id)
            if removed:
                logger.info(
                    "Replaced %d existing chunks for '%s'", removed, effective_source_id
                )

        embeddings = self.embed_texts_fn([chunk.text for chunk in chunks])
        ingested = self.vector_store.upsert_chunks(chunks, embeddings)

        return UploadResponse(
            source_id=effective_source_id,
            file_type=file_type,
            chunks_ingested=ingested,
            pages_processed=pages_processed,
            message=f"Successfully indexed '{effective_source_id}' ({ingested} chunks).",
        )

    def list_documents(self) -> list[DocumentInfo]:
        return self.vector_store.list_documents()

    def delete_document(self, source_id: str) -> int:
        deleted_chunks = self.vector_store.delete_document(source_id)
        safe_name = Path(source_id).name
        file_path = config.UPLOADS_DIR / safe_name
        if file_path.exists() and file_path.is_file():
            try:
                file_path.unlink()
            except OSError as exc:
                logger.warning("Could not delete uploaded file '%s': %s", file_path, exc)
        return deleted_chunks

    def rewrite_query(self, question: str, history: list[MessageRecord]) -> str:
        if not history or not self.groq_configured():
            return question

        history_lines = "\n".join(
            f"{m.role.capitalize()}: {m.content}" for m in history[-config.MAX_HISTORY_TURNS :]
        )
        prompt = f"Conversation history:\n{history_lines}\n\nFollow-up question: {question}"

        try:
            response = self.groq_client.chat.completions.create(
                model=config.GROQ_MODEL,
                messages=[
                    {"role": "system", "content": REWRITE_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=256,
            )
            rewritten = (response.choices[0].message.content or "").strip()
            return rewritten if rewritten else question
        except Exception as exc:
            logger.warning("Query rewrite failed, falling back to original question: %s", exc)
            return question

    def _format_context_block(self, contexts: list[RetrievedContext]) -> str:
        blocks = []
        for idx, ctx in enumerate(contexts, start=1):
            label = f"[Source {idx}: {ctx.source}"
            if ctx.page is not None:
                label += f", page {ctx.page}"
            label += f", score {ctx.score:.2f}]"
            blocks.append(f"{label}\n{ctx.text}")
        return "\n\n---\n\n".join(blocks)

    def chat(
        self,
        question: str,
        session_id: str | None = None,
        top_k: int = 5,
        source_ids: list[str] | None = None,
    ) -> ChatResponse:
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question cannot be empty.")

        active_session_id = self.history_store.ensure_session(session_id)
        recent_history = self.history_store.get_history(
            active_session_id, limit=config.MAX_HISTORY_TURNS
        )

        # Rewrite follow-up questions using recent chat history before searching
        standalone_query = self.rewrite_query(cleaned_question, recent_history)

        query_vec = self.embed_query_fn(standalone_query)
        contexts, sources = self.vector_store.search(
            query_vector=query_vec, top_k=top_k, source_ids=source_ids
        )

        # Persist user turn
        self.history_store.add_message(
            session_id=active_session_id, role="user", content=cleaned_question
        )

        if not contexts:
            answer = (
                "I couldn't find any relevant information in the uploaded documents to answer "
                "your question. Please upload a PDF or TXT document first, or broaden your "
                "document filter."
            )
            self.history_store.add_message(
                session_id=active_session_id,
                role="assistant",
                content=answer,
                sources=[],
            )
            return ChatResponse(
                session_id=active_session_id,
                answer=answer,
                sources=[],
                contexts=[],
                standalone_query=standalone_query,
                num_contexts=0,
            )

        context_block = self._format_context_block(contexts)
        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for msg in recent_history:
            if msg.role in ("user", "assistant"):
                messages.append({"role": msg.role, "content": msg.content})

        user_prompt = (
            f"Document context:\n{context_block}\n\n"
            f"User question: {cleaned_question}\n\n"
            "Provide a clear, accurate, and concise answer strictly based on the context above."
        )
        messages.append({"role": "user", "content": user_prompt})

        response = self.groq_client.chat.completions.create(
            model=config.GROQ_MODEL,
            messages=messages,
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
        )
        answer = (
            (response.choices[0].message.content or "").strip()
            if response and response.choices
            else ""
        ) or "No response generated."

        self.history_store.add_message(
            session_id=active_session_id,
            role="assistant",
            content=answer,
            sources=sources,
        )

        return ChatResponse(
            session_id=active_session_id,
            answer=answer,
            sources=sources,
            contexts=contexts,
            standalone_query=standalone_query,
            num_contexts=len(contexts),
        )

    def list_sessions(self) -> list[SessionSummary]:
        return self.history_store.list_sessions()

    def get_history(self, session_id: str) -> list[MessageRecord]:
        return self.history_store.get_history(session_id)

    def delete_session(self, session_id: str) -> bool:
        return self.history_store.delete_session(session_id)
