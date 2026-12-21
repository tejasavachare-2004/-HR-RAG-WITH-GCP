"""10 · reranker - local Hugging Face cross-encoder reranking."""

from functools import lru_cache
import logging
import time

from sentence_transformers import CrossEncoder
import torch

from hr_assistant import config

logger = logging.getLogger(__name__)


def _device() -> str:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("CrossEncoder device=%s", device)
    return device


@lru_cache(maxsize=4)
def _load_reranker(model_name: str, device: str) -> CrossEncoder:
    logger.info("Loading CrossEncoder model=%s device=%s", model_name, device)
    return CrossEncoder(model_name, device=device)


def get_reranker(
    model_name: str = config.RERANKER_MODEL_NAME,
    device: str | None = None,
) -> CrossEncoder:
    return _load_reranker(model_name, device or _device())


def rerank_with_scores(query: str, candidates: list, top_n: int = config.TOP_K_RESULTS) -> list[tuple]:
    """Re-rank candidates locally, returning (Document, relevance_score)
    pairs — the guarded search tool (hr_assistant/tools.py) uses the scores
    to gate on relevance, not just reorder. candidates is typically a wider
    shortlist (see RERANK_CANDIDATE_K)."""
    if not candidates:
        return []

    pairs = [(query, candidate.page_content) for candidate in candidates]
    started = time.perf_counter()
    raw_scores = get_reranker().predict(pairs, batch_size=min(16, len(pairs)))
    import math
    scores = [1.0 / (1.0 + math.exp(-float(score))) for score in raw_scores]
    ranked = sorted(
        zip(candidates, scores),
        key=lambda item: item[1],
        reverse=True,
    )
    logger.info(
        "CROSS_ENCODER_RERANK candidates=%d returned=%d elapsed_s=%.4f",
        len(candidates),
        min(top_n, len(ranked)),
        time.perf_counter() - started,
    )
    return ranked[:top_n]


def rerank(query: str, candidates: list, top_n: int = config.TOP_K_RESULTS) -> list:
    """Just the re-ordered Documents, no scores. Thin wrapper around
    rerank_with_scores()."""
    return [doc for doc, _score in rerank_with_scores(query, candidates, top_n)]
