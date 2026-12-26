"""Search: turn text into vectors, then find the best passages with FAISS + keywords."""
import logging
import os
import re
import threading

import faiss
import numpy as np

from config import EMBEDDING_MODEL, SIMILARITY_THRESHOLD, TOP_K

logger = logging.getLogger("documind")


# ==================== EMBEDDINGS ====================

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


class EmbeddingError(RuntimeError):
    pass


class Embedder:
    def __init__(self, model_name=EMBEDDING_MODEL):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self):
        return self._model is not None

    def load(self):
        """Load from the local cache first (works offline); download only the first time."""
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer  # slow import

                try:
                    self._model = SentenceTransformer(self.model_name, local_files_only=True)
                except Exception:
                    logger.info("Downloading embedding model %s (first run only)", self.model_name)
                    try:
                        self._model = SentenceTransformer(self.model_name)
                    except Exception as error:
                        raise EmbeddingError(
                            f"Could not load the embedding model '{self.model_name}'. "
                            "Connect to the internet once so it can be downloaded."
                        ) from error
            return self._model

    def encode(self, texts):
        vectors = self.load().encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(vectors, dtype="float32")


# ==================== VECTOR STORE ====================

STOP_WORDS = {
    "what", "is", "are", "was", "were", "the", "a", "an", "of", "in", "on", "to", "for",
    "and", "or", "does", "do", "did", "how", "when", "where", "who", "which", "why",
    "tell", "me", "about", "company", "its", "it", "their", "this", "that", "these",
    "with", "from", "can", "you", "please", "give", "there", "any", "be", "by", "as", "at",
    "document", "documents",
}


def tokenize(text):
    # Keeps e-mails, versions and decimals whole, but not a trailing full stop.
    return set(re.findall(r"[a-z0-9]+(?:[@._-][a-z0-9]+)*", text.lower()))


def keyword_score(question, document_text):
    words = tokenize(question) - STOP_WORDS
    if not words:
        return 0.0
    return len(words & tokenize(document_text)) / len(words)


class VectorStore:
    def __init__(self, embedder):
        self.embedder = embedder
        self.index = None
        self.chunks = []
        self._lock = threading.Lock()

    def rebuild(self, chunks, vectors):
        """Replace the index. Used after adding or removing documents."""
        with self._lock:
            if not chunks:
                self.index, self.chunks = None, []
                return
            index = faiss.IndexFlatIP(vectors.shape[1])  # inner product = cosine here
            index.add(np.ascontiguousarray(vectors, dtype="float32"))
            self.index, self.chunks = index, list(chunks)

    def search(self, question, top_k=TOP_K, document_ids=None):
        with self._lock:
            index, chunks = self.index, self.chunks
        if index is None:
            return []

        scores, indices = index.search(self.embedder.encode([question]), len(chunks))
        results = []
        for score, position in zip(scores[0], indices[0]):
            if position == -1:
                continue
            chunk = chunks[position]
            if document_ids and chunk["document_id"] not in document_ids:
                continue
            semantic = float(score)
            keyword = keyword_score(question, chunk["text"])
            # Drop weak matches: low similarity and few of the question's words.
            if semantic < SIMILARITY_THRESHOLD and keyword < 0.5:
                continue
            results.append({
                **chunk,
                "score": 0.65 * semantic + 0.35 * keyword,
                "semantic_score": semantic,
                "keyword_score": keyword,
            })
        results.sort(key=lambda item: item["score"], reverse=True)
        return results[:top_k]
