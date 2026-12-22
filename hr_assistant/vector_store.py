"""08 · vector_store - persistent local Qdrant storage and retrieval."""

import os
import uuid
import logging
import time
from functools import lru_cache

from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    PointStruct,
    PointIdsList,
    VectorParams,
)

from hr_assistant import config
from hr_assistant.embeddings import get_embeddings_model

_ID_NAMESPACE = uuid.UUID("5b9c1a1e-8b1a-4f7d-9d5e-2b6a7c9d1e3f")
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _qdrant_client() -> QdrantClient:
    os.makedirs(config.VECTOR_DB_DIR, exist_ok=True)
    return QdrantClient(path=config.VECTOR_DB_DIR)


def collection_exists(collection_name: str) -> bool:
    client = _qdrant_client()
    if not client.collection_exists(collection_name):
        return False
    return client.count(collection_name).count > 0


def _validate_collection_dimension(collection_name: str, embedding_dimension: int) -> None:
    client = _qdrant_client()
    if not client.collection_exists(collection_name):
        return
    collection = client.get_collection(collection_name)
    vectors = collection.config.params.vectors
    if hasattr(vectors, "size"):
        collection_dimension = vectors.size
    elif isinstance(vectors, dict):
        collection_dimension = vectors.get("size")
    else:
        return
    if collection_dimension != embedding_dimension:
        raise RuntimeError(
            f"Qdrant collection '{collection_name}' has {collection_dimension}-dimension vectors, "
            f"but Nomic embeddings are {embedding_dimension}-dimension. "
            "The collection must be recreated and re-embedded with Nomic; "
            "do not mix vectors from different embedding models."
        )


class LocalVectorStore:
    def __init__(self, collection_name: str):
        self.collection_name = collection_name
        self.client = _qdrant_client()
        self.embeddings = get_embeddings_model()

    def similarity_search(
        self,
        query: str,
        k: int = 5,
        filter_categories=None,
        active_document_ids=None,
        query_embedding: list[float] | None = None,
    ):
        if active_document_ids is not None and not active_document_ids:
            logger.info("QDRANT_RETRIEVAL candidates=0 reason=no_active_documents")
            return []
        vector = query_embedding or self.embeddings.embed_query(query)
        conditions = []
        if filter_categories:
            conditions.append(
                FieldCondition(
                    key="policy_category",
                    match=MatchAny(any=sorted(filter_categories)),
                )
            )
        if active_document_ids:
            conditions.append(
                FieldCondition(
                    key="document_id",
                    match=MatchAny(any=sorted(active_document_ids)),
                )
            )
        query_filter = Filter(must=conditions) if conditions else None
        started = time.perf_counter()
        result = self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            limit=k,
            query_filter=query_filter,
            with_payload=True,
        )
        documents = []
        for point in result.points:
            payload = point.payload or {}
            metadata = payload.get("metadata", {})
            documents.append(
                Document(
                    page_content=payload.get("page_content", ""),
                    metadata=metadata,
                )
            )
        logger.info(
            "QDRANT_RETRIEVAL candidates=%d elapsed_s=%.4f",
            len(documents),
            time.perf_counter() - started,
        )
        return documents


class LocalRetriever:
    def __init__(self, store, k: int, filter_categories=None, active_document_ids=None):
        self.store = store
        self.k = k
        self.filter_categories = filter_categories
        self.active_document_ids = active_document_ids

    def invoke(self, query: str, query_embedding: list[float] | None = None):
        return self.store.similarity_search(
            query,
            k=self.k,
            filter_categories=self.filter_categories,
            active_document_ids=self.active_document_ids,
            query_embedding=query_embedding,
        )


def load_vector_store(collection_name: str = config.QDRANT_COLLECTION_NAME, hybrid: bool = True):
    if not collection_exists(collection_name):
        raise RuntimeError(
            f"Local Qdrant collection '{collection_name}' is missing or empty. "
            "Run `.\\run.ps1` setup or `python ingest.py` once."
        )
    return LocalVectorStore(collection_name)


def _stable_chunk_id(chunk) -> str:
    key = (
        f"{chunk.metadata.get('document_id', chunk.metadata.get('source', ''))}::"
        f"{chunk.metadata.get('source_hash', '')}::"
        f"{chunk.metadata.get('page', 1)}::{chunk.page_content}"
    )
    return str(uuid.uuid5(_ID_NAMESPACE, key))


def build_vector_store(
    chunks,
    hybrid: bool = True,
    collection_name: str = config.QDRANT_COLLECTION_NAME,
    force: bool = False,
):
    client = _qdrant_client()
    embeddings = get_embeddings_model()
    dimension = embeddings.dimension

    if force and client.collection_exists(collection_name):
        client.delete_collection(collection_name)
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
        )
    else:
        _validate_collection_dimension(collection_name, dimension)

    if not chunks:
        raise ValueError("Cannot build a vector collection without document chunks.")

    vectors = embeddings.embed_documents([chunk.page_content for chunk in chunks])
    points = [
        PointStruct(
            id=_stable_chunk_id(chunk),
            vector=vectors[index],
            payload={
                "page_content": chunk.page_content,
                "policy_category": chunk.metadata.get("policy_category", "Unknown"),
                "document_id": chunk.metadata.get("document_id", ""),
                "source_hash": chunk.metadata.get("source_hash", ""),
                "source": chunk.metadata.get("source", ""),
                "metadata": chunk.metadata,
            },
        )
        for index, chunk in enumerate(chunks)
    ]
    client.upsert(collection_name=collection_name, points=points)
    return LocalVectorStore(collection_name)


def get_retriever(
    vector_store,
    k: int = config.TOP_K_RESULTS,
    filter_categories=None,
    active_document_ids=None,
):
    return LocalRetriever(
        vector_store,
        k=k,
        filter_categories=filter_categories,
        active_document_ids=active_document_ids,
    )


def delete_document_vectors(collection_name: str, document_id: str) -> None:
    client = _qdrant_client()
    if not client.collection_exists(collection_name):
        return
    client.delete(
        collection_name=collection_name,
        points_selector=Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchAny(any=[document_id]),
                )
            ]
        ),
    )


def active_document_ids(records: list[dict]) -> list[str]:
    return [
        record["document_id"]
        for record in records
        if record.get("active", True)
        and record.get("status") in (None, "indexed")
        and record.get("document_id")
    ]


def reconcile_active_document_ids(
    collection_name: str,
    active_ids: list[str],
) -> dict:
    client = _qdrant_client()
    if not client.collection_exists(collection_name):
        return {"removed_points": 0, "active_ids_present": []}

    active_set = set(active_ids)
    stale_point_ids = []
    present_ids = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            document_id = (point.payload or {}).get("document_id")
            if document_id in active_set:
                present_ids.add(document_id)
            else:
                stale_point_ids.append(point.id)
        if offset is None:
            break

    if stale_point_ids:
        client.delete(
            collection_name=collection_name,
            points_selector=PointIdsList(points=stale_point_ids),
        )
    return {
        "removed_points": len(stale_point_ids),
        "active_ids_present": sorted(present_ids),
    }


def upsert_document_chunks(
    chunks,
    collection_name: str = config.QDRANT_COLLECTION_NAME,
) -> int:
    client = _qdrant_client()
    embeddings = get_embeddings_model()
    dimension = embeddings.dimension
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
        )
    else:
        _validate_collection_dimension(collection_name, dimension)
    vectors = embeddings.embed_documents([chunk.page_content for chunk in chunks])
    points = [
        PointStruct(
            id=_stable_chunk_id(chunk),
            vector=vectors[index],
            payload={
                "page_content": chunk.page_content,
                "policy_category": chunk.metadata.get("policy_category", "Unknown"),
                "document_id": chunk.metadata.get("document_id", ""),
                "source_hash": chunk.metadata.get("source_hash", ""),
                "source": chunk.metadata.get("source", ""),
                "metadata": chunk.metadata,
            },
        )
        for index, chunk in enumerate(chunks)
    ]
    client.upsert(collection_name=collection_name, points=points)
    return len(points)
