"""07 · embeddings - local Sentence Transformers embeddings."""

from functools import lru_cache
import logging
import time

from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer
import torch

from hr_assistant import config

logger = logging.getLogger(__name__)


def _device() -> str:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("SentenceTransformer device=%s", device)
    return device


@lru_cache(maxsize=4)
def _load_model(model_name: str, device: str) -> SentenceTransformer:
    logger.info("Loading SentenceTransformer model=%s device=%s", model_name, device)
    return SentenceTransformer(model_name, device=device)


class LocalEmbeddings(Embeddings):
    def __init__(self, model_name: str, device: str):
        self.model = _load_model(model_name, device)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    @property
    def dimension(self) -> int:
        dimension = self.model.get_sentence_embedding_dimension()
        if dimension is None:
            raise RuntimeError("The configured embedding model did not report its vector dimension.")
        return dimension

    def embed_query(self, text: str) -> list[float]:
        started = time.perf_counter()
        vector = self.model.encode([text], normalize_embeddings=True)[0].tolist()
        logger.info("QUERY_EMBEDDING elapsed_s=%.4f", time.perf_counter() - started)
        return vector


@lru_cache(maxsize=4)
def get_embeddings_model(
    model_name: str = config.EMBEDDING_MODEL_NAME,
    device: str | None = None,
) -> LocalEmbeddings:
    return LocalEmbeddings(model_name, device or _device())
