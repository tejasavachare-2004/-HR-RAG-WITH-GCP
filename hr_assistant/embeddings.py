"""07 · embeddings - Nomic embeddings through the existing Ollama service."""

import json
import logging
import time
import urllib.error
import urllib.request
from functools import lru_cache

from langchain_core.embeddings import Embeddings

from hr_assistant import config

logger = logging.getLogger(__name__)

DOCUMENT_PREFIX = "search_document:"
QUERY_PREFIX = "search_query:"
EXPECTED_EMBEDDING_MODEL = "nomic-embed-text"


class OllamaEmbeddingError(RuntimeError):
    """The Nomic embedding model could not be used through Ollama."""


class NomicOllamaEmbeddings(Embeddings):
    def __init__(self, model_name: str, base_url: str):
        if model_name != EXPECTED_EMBEDDING_MODEL:
            raise OllamaEmbeddingError(
                f"Only '{EXPECTED_EMBEDDING_MODEL}' is supported; received '{model_name}'."
            )
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self._dimension = None

    def _embed(self, text: str) -> list[float]:
        payload = json.dumps({"model": self.model_name, "prompt": text}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/api/embeddings",
            data=payload,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request,
                timeout=config.OLLAMA_REQUEST_TIMEOUT,
            ) as response:
                data = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise OllamaEmbeddingError(
                f"Ollama could not generate embeddings with '{self.model_name}'. "
                "Start Ollama and confirm the model is installed."
            ) from exc
        vector = data.get("embedding")
        if not isinstance(vector, list) or not vector:
            raise OllamaEmbeddingError("Ollama returned an empty or invalid Nomic embedding.")
        vector = [float(value) for value in vector]
        if self._dimension is None:
            self._dimension = len(vector)
        elif len(vector) != self._dimension:
            raise OllamaEmbeddingError(
                f"Nomic returned inconsistent embedding dimensions: "
                f"{len(vector)} after {self._dimension}."
            )
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        started = time.perf_counter()
        vectors = [self._embed(f"{DOCUMENT_PREFIX} {text}") for text in texts]
        logger.info(
            "NOMIC_DOCUMENT_EMBEDDINGS count=%d elapsed_s=%.4f",
            len(vectors),
            time.perf_counter() - started,
        )
        return vectors

    def embed_query(self, text: str) -> list[float]:
        started = time.perf_counter()
        vector = self._embed(f"{QUERY_PREFIX} {text}")
        logger.info("NOMIC_QUERY_EMBEDDING elapsed_s=%.4f", time.perf_counter() - started)
        return vector

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._embed(f"{DOCUMENT_PREFIX} dimension-check")
        return self._dimension


@lru_cache(maxsize=4)
def get_embeddings_model(
    model_name: str = config.EMBEDDING_MODEL_NAME,
    base_url: str | None = None,
) -> NomicOllamaEmbeddings:
    return NomicOllamaEmbeddings(
        model_name=model_name,
        base_url=base_url or config.OLLAMA_BASE_URL,
    )
