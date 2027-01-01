# FUN-RAG — Intelligent Document RAG Chatbot

An intelligent, document-grounded AI chatbot built with **Retrieval-Augmented Generation (RAG)** that lets users upload **PDF** or **TXT** documents, index them locally into a lightweight **FAISS** vector store using **Hugging Face BGE embeddings**, and ask multi-turn follow-up questions powered by **Groq LLM** with persistent **SQLite conversation history**.

---

## Demo Screenshots

### 1. Product Catalogue Q&A with Source Citations & Similarity Scores
Querying `northstar_product_catalogue.pdf` for specific product attributes (color, sleeve style, price) with expandable retrieved chunks and similarity scores:

![Product Catalogue Q&A and Source Citations](assets/demo-catalogue-qa.png)

### 2. Multi-Turn Queries & Structured Table Responses
Follow-up product questions across the same session, including filtered lists rendered as structured tables with stock status:

![Multi-turn queries and structured product table](assets/demo-table-comparison.png)

### 3. Multi-Document Management & Per-Document Filtering
Managing multiple indexed PDFs (`2 docs, 15 chunks`) and scoping answers specifically to `Capstone_research_paper.pdf` for summarization and author extraction:

![Multi-document filtering on research paper](assets/demo-research-paper.png)

---

## How It Works (Process & RAG Pipeline)

The system consists of two main pipelines: **Document Ingestion** and **History-Aware Chat Retrieval**.

```mermaid
flowchart LR
    subgraph Ingest["1. Document Ingestion Pipeline"]
        A["Upload PDF / TXT"] --> B["Extract Text\n(PDFReader / UTF-8)"]
        B --> C["Preprocess & Clean\n(Unicode NFKC, whitespace, hyphen fixes)"]
        C --> D["Chunk Text\n(SentenceSplitter: 700 / 150)"]
        D --> E["Embed Chunks\n(BAAI/bge-large-en-v1.5, 1024-dim)"]
        E --> F["Store in FAISS\n(IndexFlatIP + metadata JSON)"]
    end

    subgraph Query["2. Multi-Turn Query & Generation Pipeline"]
        Q["User Question\n(+ session_id)"] --> H["Load Recent History\n(SQLite)"]
        H --> R["Rewrite Query\n(Groq LLM standalone query)"]
        R --> EQ["Embed Query\n(BGE instruction prefix)"]
        EQ --> S["Cosine Similarity Search\n(FAISS + optional doc filter)"]
        F -.-> S
        S --> G["Generate Grounded Answer\n(Groq LLM + Context + History)"]
        G --> P["Save Turn to SQLite\n& Return Answer + Sources"]
    end
```

### Step-by-Step Flow

1. **Upload & Validation (`POST /upload`)**: Validates `.pdf` / `.txt` extension, non-empty content, and size limit (`25 MB` default), then saves files to `uploads/`.
2. **Extraction & Preprocessing (`data_loader.py`)**:
   - PDFs are parsed page-by-page using LlamaIndex `PDFReader`, preserving page numbers.
   - TXT files are decoded safely across `utf-8-sig`, `utf-8`, `cp1252`, and `latin-1`.
   - `clean_text()` normalizes Unicode (`NFKC`), strips control characters/null bytes, fixes hyphenated line breaks, and collapses excess whitespace.
3. **Chunking (`data_loader.py`)**: Splits cleaned text using LlamaIndex `SentenceSplitter` (`chunk_size=700`, `chunk_overlap=150`), attaching `source_id`, `file_type`, `chunk_index`, and `page` metadata.
4. **Embedding (`data_loader.py`)**: Uses Hugging Face `BAAI/bge-large-en-v1.5` (lazy-loaded singleton) to produce L2-normalized 1024-dimensional vectors. Queries automatically include the BGE retrieval instruction prefix for higher recall.
5. **Vector Storage (`vector_db.py`)**: Persists normalized vectors in a lightweight local **FAISS `IndexFlatIP`** index (`faiss_index/documents.faiss`) with aligned metadata (`faiss_index/documents.json`) written atomically via temp files + `os.replace`. Supports cosine similarity search, optional per-document filtering (`source_ids`), replace-on-reupload, listing, and deletion.
6. **Conversational Memory (`chat_history.py`)**: Stores sessions, user/assistant messages, cited sources, and timestamps in SQLite (`chat_history.db`). Sessions are auto-titled from the first user message.
7. **History-Aware Retrieval & Answer Generation (`rag_service.py`)**:
   - If prior messages exist, Groq rewrites follow-up references (e.g., *"What sizes does it come in?"*) into a standalone search query.
   - Retrieves top-k chunks with cosine similarity scores (0.0–1.0).
   - If no matching context exists, responds gracefully without hallucinating.
   - Calls Groq with a strict document-grounding system prompt, recent conversation history, and retrieved chunks (with source/page/score labels).

---

## Models Used

| Purpose | Model | Provider | Details |
|---|---|---|---|
| **Embeddings** | `BAAI/bge-large-en-v1.5` | Hugging Face (`sentence-transformers`) | 1024-dim normalized vectors; lazy-loaded once per process; uses BGE query instruction prefix at search time |
| **LLM (Generation & Query Rewriting)** | `openai/gpt-oss-120b` *(default)* | Groq API | Grounded answer generation (`temperature=0.2`, `max_tokens=1024`) and follow-up query rewriting (`temperature=0.0`, `max_tokens=256`) |

> **Alternative Groq models** (set via `GROQ_MODEL` in `.env`): `openai/gpt-oss-20b` (faster/smaller) or `qwen/qwen3.8-27b`.  
> *(Note: `llama-3.3-70b-versatile` was deprecated by Groq on August 16, 2026 and replaced by `openai/gpt-oss-120b`.)*

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Language & Runtime** | Python 3.12 (`uv` package manager) |
| **Document Parsing & Chunking** | LlamaIndex (`llama-index-core`, `llama-index-readers-file`, `SentenceSplitter`, `PDFReader`) |
| **Embeddings** | Hugging Face `sentence-transformers` (`BAAI/bge-large-en-v1.5`) + PyTorch |
| **Vector Database** | FAISS (`faiss-cpu`) — lightweight local `IndexFlatIP` cosine similarity |
| **LLM Inference** | Groq Python SDK (`openai/gpt-oss-120b`) |
| **Chat History Storage** | SQLite (`sqlite3`, Python stdlib) |
| **Backend API** | FastAPI + Uvicorn + Pydantic v2 + `python-multipart` |
| **Frontend UI** | Streamlit (`st.chat_message`, `st.chat_input`, sidebar controls) |
| **Testing** | Pytest + FastAPI `TestClient` (`httpx`) |

---

## Project Structure & Implementation

```text
FUN-RAG/
├── config.py              # Centralized environment configuration (.env loading)
├── custom_types.py        # Pydantic request/response and internal data models
├── data_loader.py         # PDF/TXT extraction, text cleaning, chunking, BGE embeddings
├── vector_db.py           # Persistent FAISSStorage (cosine search, doc filter, CRUD)
├── chat_history.py        # SQLite ChatHistoryStore (sessions, messages, sources)
├── rag_service.py         # RAGService orchestration (ingest, rewrite, retrieve, generate)
├── main.py                # FastAPI REST endpoints & CORS middleware
├── streamlit_app.py       # Multi-turn Streamlit chatbot UI
├── docs/                  # Sample PDF/TXT documents & test questions
├── assets/                # Demo screenshots used in this README
├── tests/                 # Local offline unit & API tests (gitignored)
├── .env.example           # Sample environment variable template
├── .gitignore             # Excludes secrets, caches, uploads, FAISS index & SQLite DB
├── pyproject.toml         # Project metadata, dependencies & pytest config
└── uv.lock                # Locked dependency versions
```

### Assignment Requirement Mapping

| # | Requirement | Implemented In |
|---|---|---|
| 1 | AI chatbot using an LLM | `rag_service.py`, `main.py` (Groq `openai/gpt-oss-120b`) |
| 2 | Upload PDF or text documents | `main.py` (`POST /upload`), `streamlit_app.py` |
| 3 | Extract & preprocess document content | `data_loader.py` (`PDFReader`, TXT decoder, `clean_text`) |
| 4 | Split documents into smaller chunks | `data_loader.py` (LlamaIndex `SentenceSplitter`) |
| 5 | Generate embeddings with a pretrained model | `data_loader.py` (`BAAI/bge-large-en-v1.5`) |
| 6 | Store embeddings in FAISS/ChromaDB | `vector_db.py` (persistent `FAISSStorage`) |
| 7 | Retrieve relevant info for queries | `vector_db.py` (cosine search + `source_ids` filtering) |
| 8 | Generate answers using an LLM | `rag_service.py` (document-grounded Groq completion) |
| 9 | Maintain conversational history | `chat_history.py` (SQLite sessions + query rewriting) |
| 10 | FastAPI endpoint for chatbot interaction | `main.py` (`/chat`, `/upload`, `/documents`, `/sessions`, `/history`) |

---

## Setup & Running Locally

### 1. Install dependencies

Using [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
```

### 2. Configure environment variables

Copy `.env.example` to `.env` and set your Groq API key:

```powershell
Copy-Item .env.example .env
```

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

### 3. Start the FastAPI backend

```bash
uv run uvicorn main:app --reload
```

Interactive Swagger API docs: `http://127.0.0.1:8000/docs`

### 4. Start the Streamlit frontend

In a second terminal:

```bash
uv run streamlit run streamlit_app.py
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service status, FAISS document/chunk counts, active models |
| `POST` | `/upload` | Upload and index a `.pdf` or `.txt` file (`?replace=true`) |
| `GET` | `/documents` | List indexed documents, file types, chunk counts, timestamps |
| `DELETE` | `/documents/{source_id}` | Remove a document from FAISS and `uploads/` |
| `POST` | `/chat` | Ask a question (`question`, optional `session_id`, `top_k`, `source_ids`) |
| `GET` | `/sessions` | List saved conversation sessions ordered by latest activity |
| `GET` | `/history/{session_id}` | Retrieve full message history for a session |
| `DELETE` | `/history/{session_id}` | Delete a conversation session and its messages |

### Example Request (`POST /chat`)

```json
{
  "question": "Do you have a blue full-sleeve kurti?",
  "top_k": 5
}
```

Follow-up question (reuse the returned `session_id`):

```json
{
  "question": "What sizes are available for it?",
  "session_id": "<session_id_from_previous_response>",
  "top_k": 5
}
```

---

## Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | *(required)* | API key for Groq LLM inference |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq chat model ID |
| `EMBEDDING_MODEL` | `BAAI/bge-large-en-v1.5` | Hugging Face embedding model |
| `CHUNK_SIZE` | `700` | `SentenceSplitter` chunk size (tokens) |
| `CHUNK_OVERLAP` | `150` | Overlap between adjacent chunks (tokens) |
| `FAISS_INDEX_DIR` | `./faiss_index` | Directory storing `.faiss` and `.json` files |
| `FAISS_INDEX_NAME` | `documents` | Base filename for the FAISS index |
| `UPLOADS_DIR` | `./uploads` | Directory where uploaded files are saved |
| `CHAT_DB_PATH` | `./chat_history.db` | Path to SQLite conversation history DB |
| `MAX_UPLOAD_SIZE_MB` | `25` | Max allowed file upload size |
| `MAX_HISTORY_TURNS` | `6` | Recent messages passed for rewriting/context |
| `API_BASE_URL` | `http://127.0.0.1:8000` | FastAPI base URL used by Streamlit |

---

## Running Tests

Offline automated tests cover text preprocessing, `.txt` chunking, invalid file handling, FAISS upsert/search/filtering/persistence/deletion, and end-to-end FastAPI endpoints:

```bash
uv run pytest -v
```

> **Note on encrypted PDFs:** Standard unencrypted PDFs work out of the box. If you need to ingest AES-encrypted PDFs with `pypdf`, install `cryptography` (`uv add cryptography`).

## 👤 Author
**[pardhu01010](https://github.com/pardhu01010)**

Made with ❤️
