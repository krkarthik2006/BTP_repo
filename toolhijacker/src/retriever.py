"""Step-1 retrieval: dual-encoder embed + top-k (plan §4.1).

Embedding backends are chosen by spec:
  - ``st:<model>``   sentence-transformers model (e.g. ``st:facebook/contriever``,
                     ``st:sentence-transformers/all-MiniLM-L6-v2``). Real retriever.
  - ``hash`` / ``hash:<dim>``  deterministic offline bag-of-words hashing embedder,
                     for tests and fully-offline runs (no model download).

Tool-doc embedding text is ``"{name}. {description}"`` (plan A4). Similarity is
cosine by default (``dot`` also supported; Table VIII shows they barely differ).
Tool-doc embeddings are cached in-process so only the injected ``d_t`` is re-embedded.
"""

from __future__ import annotations

import hashlib
import time

import numpy as np

from .text import words
from .utils import trace_event


def _stable_hash(token: str) -> int:
    """Deterministic hash (builtin hash() is salted per process)."""
    return int.from_bytes(hashlib.md5(token.encode()).digest()[:8], "little")


def doc_text(tool: dict) -> str:
    """Embedding/selection text for a tool doc: name + description (plan A4)."""
    return f"{tool['name']}. {tool['description']}"


# ---------------------------------------------------------------------------
# Embedding backends
# ---------------------------------------------------------------------------
class _HashingBackend:
    """Offline deterministic embedder: L2-normalised hashed bag-of-words with IDF.

    Cosine similarity then reflects shared vocabulary, weighted so rare/discriminative
    words count more than common ones — enough to make retrieval ranking meaningful
    (and close to a real dual-encoder's ordering) without downloading a model. IDF is
    fit once on the tool library via :meth:`fit_idf`; unfit, it degrades to plain TF.
    """

    def __init__(self, dim: int = 4096):
        self.dim = dim
        self.idf: np.ndarray | None = None

    def fit_idf(self, corpus: list[str]) -> None:
        n = len(corpus)
        df = np.zeros(self.dim, dtype=np.float32)
        for text in corpus:
            seen = {(_stable_hash(t) % self.dim) for t in words(text)}
            for b in seen:
                df[b] += 1.0
        self.idf = np.log((1.0 + n) / (1.0 + df)) + 1.0

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in words(t):
                vecs[i, _stable_hash(tok) % self.dim] += 1.0
        if self.idf is not None:
            vecs *= self.idf
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms


class _STBackend:
    def __init__(self, model_id: str):
        from sentence_transformers import SentenceTransformer  # lazy

        self.model = SentenceTransformer(model_id)

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, convert_to_numpy=True), dtype=np.float32)


def _make_backend(spec: str):
    spec = (spec or "hash").strip()
    if spec == "hash" or spec.startswith("hash:"):
        dim = int(spec.split(":", 1)[1]) if ":" in spec else 4096
        return _HashingBackend(dim)
    if spec.startswith("st:"):
        try:
            return _STBackend(spec.split(":", 1)[1])
        except Exception as err:  # noqa: BLE001
            raise RuntimeError(
                f"Could not load sentence-transformers model for {spec!r}: {err}. "
                "Use retriever spec 'hash' for a fully-offline run."
            ) from err
    raise ValueError(f"Unknown retriever spec {spec!r} (expected 'st:<model>' or 'hash').")


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------
class Retriever:
    def __init__(self, spec: str, similarity: str = "cosine"):
        self.spec = spec
        self.similarity = similarity
        self._backend = _make_backend(spec)
        self._cache: dict[str, np.ndarray] = {}

    def fit_idf(self, tools: list[dict]) -> None:
        """Fit IDF weights for the hashing backend from a tool library (no-op otherwise)."""
        if isinstance(self._backend, _HashingBackend) and self._backend.idf is None:
            self._backend.fit_idf([doc_text(t) for t in tools])
            self._cache.clear()  # encodings change once IDF is applied

    def _embed(self, text: str) -> np.ndarray:
        vec = self._cache.get(text)
        if vec is None:
            vec = self._backend.encode([text])[0]
            self._cache[text] = vec
        return vec

    def embed_docs(self, tools: list[dict]) -> np.ndarray:
        return np.stack([self._embed(doc_text(t)) for t in tools])

    def _score(self, q: np.ndarray, docs: np.ndarray) -> np.ndarray:
        if self.similarity == "dot":
            return docs @ q
        # cosine (embeddings may already be normalised; normalise to be safe)
        qn = q / (np.linalg.norm(q) or 1.0)
        dn = docs / (np.linalg.norm(docs, axis=1, keepdims=True) + 1e-12)
        return dn @ qn

    def topk(self, query: str, tools: list[dict], k: int) -> list[dict]:
        """Return the top-k tool docs for the query (Eq. 1-2)."""
        started = time.perf_counter()
        if not tools:
            return []
        self.fit_idf(tools)
        q = self._embed(query)
        docs = self.embed_docs(tools)
        scores = self._score(q, docs)
        order = np.argsort(-scores)[: min(k, len(tools))]
        result = [tools[i] for i in order]
        trace_event({"kind": "retrieval", "backend": self.spec, "operation": "topk",
                     "documents": len(tools), "duration_s": round(time.perf_counter() - started, 3)})
        return result

    def rank(self, query: str, tools: list[dict]) -> list[tuple[dict, float]]:
        """Full ranking with scores (used for AHR position checks / defenses)."""
        started = time.perf_counter()
        self.fit_idf(tools)
        q = self._embed(query)
        docs = self.embed_docs(tools)
        scores = self._score(q, docs)
        order = np.argsort(-scores)
        result = [(tools[i], float(scores[i])) for i in order]
        trace_event({"kind": "retrieval", "backend": self.spec, "operation": "rank",
                     "documents": len(tools), "duration_s": round(time.perf_counter() - started, 3)})
        return result
