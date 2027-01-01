from pathlib import Path
import os

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

# LLM settings (Groq)
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))
LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "1024"))

# Embedding settings (Hugging Face sentence-transformers)
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-en-v1.5")
BGE_QUERY_INSTRUCTION: str = (
    "Represent this sentence for searching relevant passages: "
)

# Document chunking settings (LlamaIndex SentenceSplitter)
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "700"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "150"))

# Persistent storage settings (FAISS + SQLite + uploads)
FAISS_INDEX_DIR: str = os.getenv(
    "FAISS_INDEX_DIR", str(BASE_DIR / "faiss_index")
)
FAISS_INDEX_NAME: str = os.getenv("FAISS_INDEX_NAME", "documents")
UPLOADS_DIR: Path = Path(os.getenv("UPLOADS_DIR", str(BASE_DIR / "uploads")))
CHAT_DB_PATH: str = os.getenv("CHAT_DB_PATH", str(BASE_DIR / "chat_history.db"))

# Upload & conversation history limits
ALLOWED_EXTENSIONS: set[str] = {".pdf", ".txt"}
MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "25"))
MAX_HISTORY_TURNS: int = int(os.getenv("MAX_HISTORY_TURNS", "6"))

# Frontend -> Backend API URL
API_BASE_URL: str = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
