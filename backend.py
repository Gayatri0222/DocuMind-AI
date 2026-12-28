"""FastAPI backend: the API the screen talks to. Swagger UI: http://127.0.0.1:8000/docs"""
from contextlib import asynccontextmanager
from functools import lru_cache
import logging
from typing import Literal

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from ai import AIError, LLMHandler, RAGPipeline, Summarizer
from config import MAX_UPLOAD_MB
from documents import DocumentError, DocumentLibrary, DocumentNotFound
from search import Embedder, EmbeddingError, VectorStore

logger = logging.getLogger("documind")


# ==================== REQUEST AND RESPONSE SHAPES ====================

class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    ollama_running: bool
    model: str
    model_available: bool
    embedding_model: str
    documents: int


class DocumentInfo(BaseModel):
    id: str
    name: str
    size_bytes: int
    status: Literal["uploaded", "ready", "failed"]
    error: str | None = None
    pages: int
    chunks: int
    words: int
    summary_status: Literal["not_started", "pending", "running", "ready", "failed"]
    summary_progress: str | None = None
    uploaded_at: str


class UploadResult(BaseModel):
    filename: str
    accepted: bool
    message: str
    document: DocumentInfo | None = None


class UploadResponse(BaseModel):
    results: list[UploadResult]


class ProcessRequest(BaseModel):
    document_ids: list[str] | None = Field(
        default=None, description="Leave empty to process every uploaded, unprocessed document.")


class DocumentList(BaseModel):
    documents: list[DocumentInfo]


class SummaryContent(BaseModel):
    category: str
    overview: str
    detailed_summary: str
    key_topics: list[str]
    important_concepts: list[str]
    key_takeaways: list[str]
    dates_and_facts: list[str]
    warning: str | None = None


class SummaryResponse(BaseModel):
    document_id: str
    name: str
    status: Literal["not_started", "pending", "running", "ready", "failed"]
    progress: str | None = None
    error: str | None = None
    summary: SummaryContent | None = None


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)
    document_ids: list[str] | None = None

    @field_validator("question")
    @classmethod
    def not_blank(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("Question must not be blank.")
        return value


class Source(BaseModel):
    number: int
    document_id: str
    document_name: str
    page: int | None
    excerpt: str
    score: float
    semantic_score: float
    keyword_score: float
    cited: bool


class ChatResponse(BaseModel):
    answer: str
    found: bool
    standalone_question: str
    sources: list[Source]
    warning: str | None = None


class MessageResponse(BaseModel):
    message: str


# ==================== SHARED OBJECTS ====================

class Services:
    def __init__(self, embedder=None, llm=None, data_dir=None):
        self.embedder = embedder or Embedder()
        self.llm = llm or LLMHandler()
        store = VectorStore(self.embedder)
        kwargs = {"data_dir": data_dir} if data_dir else {}
        self.library = DocumentLibrary(store, Summarizer(self.llm, self.embedder), **kwargs)
        self.rag = RAGPipeline(store, self.llm)


@lru_cache
def get_services():
    return Services()


# ==================== APP SETUP ====================

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app):
    app.dependency_overrides.get(get_services, get_services)()  # load saved documents at start
    logger.info("DocuMind API ready")
    yield


app = FastAPI(title="DocuMind AI API", version="2.0.0", lifespan=lifespan,
              description="Document intelligence: upload, summarise and chat.")


@app.exception_handler(Exception)
async def unexpected_error(request: Request, error: Exception):
    logger.error("Unhandled error on %s", request.url.path, exc_info=error)
    return JSONResponse(status_code=500, content={"detail": "Unexpected server error. See the API window."})


# ==================== HEALTH ROUTE ====================

@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health(services: Services = Depends(get_services)):
    running, available = services.llm.status()
    return HealthResponse(
        status="ok" if running and available else "degraded",
        ollama_running=running, model=services.llm.model, model_available=available,
        embedding_model=services.embedder.model_name, documents=len(services.library.list()),
    )


# ==================== DOCUMENT ROUTES ====================

NOT_FOUND = "Document not found."


@app.post("/upload", response_model=UploadResponse, tags=["Documents"])
def upload(files: list[UploadFile] = File(...), services: Services = Depends(get_services)):
    """Store PDF/TXT files. Call /process next to index them."""
    limit = MAX_UPLOAD_MB * 1024 * 1024
    results = []
    for file in files:
        name = file.filename or "document"
        data = file.file.read(limit + 1)
        try:
            if len(data) > limit:
                raise DocumentError(f"File is larger than {MAX_UPLOAD_MB} MB.")
            record, duplicate = services.library.add(name, data)
            results.append(UploadResult(filename=name, accepted=True, document=record,
                                        message="Already uploaded." if duplicate else "Uploaded."))
        except DocumentError as error:
            results.append(UploadResult(filename=name, accepted=False, message=str(error)))
    return UploadResponse(results=results)


@app.post("/process", response_model=DocumentList, tags=["Documents"])
def process(request: ProcessRequest, services: Services = Depends(get_services)):
    """Index documents and start their summaries in the background.
    Passing the id of an already indexed document re-creates its summary."""
    library = services.library
    ids = request.document_ids
    if ids is None:
        ids = [r["id"] for r in library.list() if r["status"] == "uploaded"]
    if not ids:
        raise HTTPException(400, "There are no documents waiting to be processed.")
    try:
        for document_id in ids:  # validate all ids before doing any work
            library.get(document_id)
        return DocumentList(documents=[library.process(i) for i in ids])
    except DocumentNotFound:
        raise HTTPException(404, NOT_FOUND)
    except EmbeddingError as error:
        raise HTTPException(503, str(error))


@app.get("/documents", response_model=DocumentList, tags=["Documents"])
def list_documents(services: Services = Depends(get_services)):
    return DocumentList(documents=services.library.list())


@app.get("/documents/{document_id}/summary", response_model=SummaryResponse, tags=["Documents"])
def summary(document_id: str, services: Services = Depends(get_services)):
    try:
        record = services.library.get(document_id)
    except DocumentNotFound:
        raise HTTPException(404, NOT_FOUND)
    return SummaryResponse(document_id=record["id"], name=record["name"], status=record["summary_status"],
                           progress=record["summary_progress"], error=record["summary_error"],
                           summary=record["summary"])


@app.delete("/documents/{document_id}", response_model=MessageResponse, tags=["Documents"])
def delete_document(document_id: str, services: Services = Depends(get_services)):
    try:
        services.library.delete(document_id)
    except DocumentNotFound:
        raise HTTPException(404, NOT_FOUND)
    logger.info("Deleted document %s", document_id)
    return MessageResponse(message="Document removed.")


@app.delete("/documents", response_model=MessageResponse, tags=["Documents"])
def reset_documents(services: Services = Depends(get_services)):
    """Remove every document (the Reset button)."""
    return MessageResponse(message=f"Removed {services.library.reset()} document(s).")


# ==================== CHAT ROUTE ====================

@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
def chat(request: ChatRequest, services: Services = Depends(get_services)):
    ready = {r["id"] for r in services.library.list() if r["status"] == "ready"}
    if not ready:
        raise HTTPException(409, "Upload and process a document first.")
    if request.document_ids and not set(request.document_ids) <= ready:
        raise HTTPException(404, "One of the selected documents is not indexed.")
    try:
        return services.rag.answer(request.question, [t.model_dump() for t in request.history],
                                   request.document_ids)
    except (AIError, EmbeddingError) as error:
        logger.warning("Chat unavailable: %s", error)
        raise HTTPException(503, str(error))
