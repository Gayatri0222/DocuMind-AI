"""All settings in one place. Override any of them in a .env file (see .env.example)."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# LLM (Ollama). Without an API key the model runs on your computer.
# With OLLAMA_API_KEY set, Ollama Cloud is used instead (needed on Streamlit Cloud).
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", "").strip()
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL", "https://ollama.com" if OLLAMA_API_KEY else "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma4:31b" if OLLAMA_API_KEY else "qwen3.5:2b-q4_K_M")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "600"))

# Embeddings and retrieval
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "700"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
TOP_K = int(os.getenv("TOP_K", "5"))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.25"))

# Summaries: characters of document text sent to the model in one call
SECTION_CHARS = int(os.getenv("SECTION_CHARS", "6000"))

# Uploads and storage
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))
DATA_DIR = Path(os.getenv("DATA_DIR") or BASE_DIR / "data")

# Where the frontend finds the backend
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
