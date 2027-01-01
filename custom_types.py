from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    text: str
    source_id: str
    file_type: str
    chunk_index: int
    page: int | None = None


class UploadResponse(BaseModel):
    source_id: str
    file_type: str
    chunks_ingested: int
    pages_processed: int | None = None
    message: str


class DocumentInfo(BaseModel):
    source_id: str
    file_type: str
    chunk_count: int
    uploaded_at: str | None = None


class RetrievedContext(BaseModel):
    text: str
    source: str
    score: float
    page: int | None = None
    chunk_index: int | None = None


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question for the chatbot")
    session_id: str | None = Field(
        default=None, description="Existing session ID to continue conversation"
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve")
    source_ids: list[str] | None = Field(
        default=None, description="Optional list of document source IDs to filter retrieval"
    )


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: list[str]
    contexts: list[RetrievedContext]
    standalone_query: str
    num_contexts: int


class MessageRecord(BaseModel):
    id: int
    session_id: str
    role: str
    content: str
    sources: list[str] = Field(default_factory=list)
    created_at: str


class SessionSummary(BaseModel):
    session_id: str
    title: str
    message_count: int
    created_at: str
    updated_at: str


class SessionHistoryResponse(BaseModel):
    session_id: str
    messages: list[MessageRecord]


class DeleteResponse(BaseModel):
    deleted: bool
    message: str


class HealthResponse(BaseModel):
    status: str
    vector_store: str
    collection: str
    document_count: int
    chunk_count: int
    llm_model: str
    embedding_model: str
    groq_configured: bool
