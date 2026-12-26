"""Documents: read PDF/TXT, cut into chunks, and save the library under data/."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import shutil
import threading
import uuid

import numpy as np
import pymupdf

from config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR

logger = logging.getLogger("documind")


# ==================== READING FILES ====================

class DocumentError(ValueError):
    """A file that cannot be used (wrong type, empty, damaged, scanned...)."""


SUPPORTED_EXTENSIONS = ("pdf", "txt")


def get_extension(file_name):
    return file_name.lower().rsplit(".", 1)[-1] if "." in file_name else ""


def validate_file(file_name, file_bytes):
    """Cheap checks done at upload time."""
    extension = get_extension(file_name)
    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentError("Only PDF and TXT files are supported.")
    if not file_bytes:
        raise DocumentError("The file is empty.")
    if extension == "pdf" and b"%PDF" not in file_bytes[:1024]:
        raise DocumentError("This is not a valid PDF file.")
    if extension == "txt" and b"\x00" in file_bytes[:4096] and not file_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise DocumentError("This looks like a binary file, not a text file.")


def _decode_text(file_bytes):
    if file_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):  # Windows Notepad "Unicode"
        return file_bytes.decode("utf-16", errors="replace")
    try:
        return file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        return file_bytes.decode("cp1252", errors="replace")


def extract_text(file_name, file_bytes):
    """Extract text page by page. TXT files have page = None."""
    validate_file(file_name, file_bytes)
    documents = []

    if get_extension(file_name) == "pdf":
        try:
            with pymupdf.open(stream=file_bytes, filetype="pdf") as pdf:
                if pdf.needs_pass:
                    raise DocumentError("The PDF is password protected.")
                for page_number, page in enumerate(pdf, start=1):
                    text = page.get_text("text", sort=True).strip()
                    if text:
                        documents.append({"text": text, "source": file_name, "page": page_number})
        except DocumentError:
            raise
        except Exception as error:
            raise DocumentError("The PDF is damaged and could not be read.") from error
    else:
        text = _decode_text(file_bytes).strip()
        if text:
            documents.append({"text": text, "source": file_name, "page": None})

    if not documents:
        raise DocumentError("No readable text found. The document may be empty or scanned images.")
    return documents


# ==================== CHUNKING ====================

def split_text_into_chunks(documents, chunk_size=700, chunk_overlap=100):
    if chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than chunk size.")

    chunks = []
    for document in documents:
        text = document["text"]
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))

            # Avoid cutting a word at the end of the chunk.
            if end < len(text):
                boundary = max(text.rfind(" ", start, end), text.rfind("\n", start, end))
                if boundary > start:
                    end = boundary

            chunk = text[start:end].strip()
            if chunk:
                chunks.append({"text": chunk, "source": document["source"], "page": document["page"]})

            if end >= len(text):
                break

            next_start = max(end - chunk_overlap, start + 1)
            # Also avoid starting the next chunk in the middle of a word.
            space = text.find(" ", next_start, end)
            if space != -1 and not text[next_start - 1].isspace():
                next_start = space + 1
            start = next_start
    return chunks


# ==================== DOCUMENT LIBRARY ====================

class DocumentNotFound(KeyError):
    pass


class DocumentLibrary:
    def __init__(self, vector_store, summarizer, data_dir=DATA_DIR):
        self.vector_store = vector_store
        self.summarizer = summarizer
        self.root = Path(data_dir) / "documents"
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.process_lock = threading.Lock()
        self.worker = ThreadPoolExecutor(max_workers=1)  # one summary at a time
        self.records = {}
        self._load()

    # ---------- persistence ----------
    def _folder(self, document_id):
        return self.root / document_id

    def _save(self, record):
        path = self._folder(record["id"]) / "meta.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)

    def _load(self):
        for path in self.root.glob("*/meta.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                logger.warning("Skipping unreadable record %s", path)
                continue
            self.records[record["id"]] = record
            if record["summary_status"] in ("pending", "running"):
                record["summary_status"] = "failed"
                record["summary_error"] = "Interrupted by a restart. Press Retry summary."
                self._save(record)
        self._reindex()

    def _reindex(self):
        chunks, vectors = [], []
        with self.lock:
            for record in self.list():
                if record["status"] != "ready":
                    continue
                folder = self._folder(record["id"])
                chunks += json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
                vectors.append(np.load(folder / "vectors.npy"))
            self.vector_store.rebuild(chunks, np.vstack(vectors) if vectors else None)

    # ---------- reading ----------
    def list(self):
        with self.lock:
            return sorted(self.records.values(), key=lambda r: r["uploaded_at"])

    def get(self, document_id):
        with self.lock:
            if document_id not in self.records:
                raise DocumentNotFound(document_id)
            return self.records[document_id]

    # ---------- changing ----------
    def add(self, file_name, file_bytes):
        """Store an upload. Returns (record, is_duplicate)."""
        name = file_name.replace("\\", "/").rsplit("/", 1)[-1].strip() or "document"
        validate_file(name, file_bytes)
        digest = hashlib.sha256(file_bytes).hexdigest()
        with self.lock:
            for record in self.records.values():
                if record["sha256"] == digest:
                    return record, True
            existing = {r["name"] for r in self.records.values()}
            stem, extension = name.rsplit(".", 1)
            counter = 2
            while name in existing:  # different content, same file name
                name = f"{stem} ({counter}).{extension}"
                counter += 1
            record = {
                "id": uuid.uuid4().hex[:12], "name": name, "sha256": digest,
                "size_bytes": len(file_bytes), "status": "uploaded", "error": None,
                "pages": 0, "chunks": 0, "words": 0,
                "summary_status": "not_started", "summary_progress": None,
                "summary_error": None, "summary": None,
                "uploaded_at": datetime.now(timezone.utc).isoformat(),
            }
            self._folder(record["id"]).mkdir(parents=True)
            (self._folder(record["id"]) / f"original.{get_extension(name)}").write_bytes(file_bytes)
            self.records[record["id"]] = record
            self._save(record)
            return record, False

    def _pages(self, record):
        path = self._folder(record["id"]) / f"original.{get_extension(record['name'])}"
        return extract_text(record["name"], path.read_bytes())

    def process(self, document_id):
        """Extract, chunk, embed and index one document, then queue its summary."""
        with self.process_lock:
            record = self.get(document_id)
            if record["status"] != "ready":
                try:
                    pages = self._pages(record)
                    chunks = split_text_into_chunks(pages, CHUNK_SIZE, CHUNK_OVERLAP)
                    for chunk in chunks:
                        chunk["document_id"] = document_id
                    vectors = self.vector_store.embedder.encode([c["text"] for c in chunks])
                except DocumentError as error:
                    with self.lock:
                        if document_id in self.records:
                            record.update(status="failed", error=str(error))
                            self._save(record)
                    return record
                with self.lock:
                    if document_id not in self.records:  # deleted while processing
                        raise DocumentNotFound(document_id)
                    folder = self._folder(document_id)
                    (folder / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
                    np.save(folder / "vectors.npy", vectors)
                    record.update(status="ready", error=None, chunks=len(chunks), pages=len(pages),
                                  words=sum(len(p["text"].split()) for p in pages))
                    self._save(record)
                    self._reindex()
            self.queue_summary(document_id)
            return record

    def queue_summary(self, document_id):
        with self.lock:
            record = self.get(document_id)
            if record["summary_status"] in ("pending", "running"):
                return
            record.update(summary_status="pending", summary_progress="Waiting", summary_error=None)
            self._save(record)
        self.worker.submit(self._summarize, document_id)

    def _update(self, document_id, **changes):
        with self.lock:
            record = self.records.get(document_id)
            if record is None:
                raise DocumentNotFound(document_id)
            record.update(changes)
            self._save(record)

    def _summarize(self, document_id):
        try:
            record = self.get(document_id)
            self._update(document_id, summary_status="running")
            summary = self.summarizer.summarize(
                self._pages(record),
                progress=lambda message: self._update(document_id, summary_progress=message),
            )
            self._update(document_id, summary_status="ready", summary=summary, summary_progress=None)
        except DocumentNotFound:
            logger.info("Document %s was removed; summary cancelled", document_id)
        except Exception as error:
            logger.exception("Summary failed for %s", document_id)
            try:
                self._update(document_id, summary_status="failed", summary_error=str(error), summary_progress=None)
            except DocumentNotFound:
                pass

    def delete(self, document_id):
        with self.lock:
            self.get(document_id)
            del self.records[document_id]
            shutil.rmtree(self._folder(document_id), ignore_errors=True)
            self._reindex()

    def reset(self):
        with self.lock:
            count = len(self.records)
            for document_id in list(self.records):
                del self.records[document_id]
                shutil.rmtree(self._folder(document_id), ignore_errors=True)
            self._reindex()
            return count
