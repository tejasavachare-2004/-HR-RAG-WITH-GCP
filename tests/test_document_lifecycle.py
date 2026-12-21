import hashlib
import os
from types import SimpleNamespace

from langchain_core.documents import Document

from hr_assistant import config
from hr_assistant import vector_store
from hr_assistant.ingestion import (
    delete_document,
    ingest_uploaded_file,
    list_documents,
)
from hr_assistant.splitter import split_into_chunks


class _FakeEmbeddings:
    dimension = 32

    def embed_query(self, text):
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [float(byte) / 255.0 for byte in digest[:16]] + [0.0] * 16

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


def _setup(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "STORAGE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DOCUMENTS_DIR", str(tmp_path / "documents"))
    monkeypatch.setattr(config, "PROCESSED_DIR", str(tmp_path / "processed"))
    monkeypatch.setattr(config, "METADATA_DIR", str(tmp_path / "metadata"))
    monkeypatch.setattr(config, "VECTOR_DB_DIR", str(tmp_path / "vector_db"))
    monkeypatch.setattr(config, "QDRANT_COLLECTION_NAME", "test_policies")
    monkeypatch.setattr(vector_store, "get_embeddings_model", lambda: _FakeEmbeddings())
    vector_store._qdrant_client.cache_clear()
    os.makedirs(config.DOCUMENTS_DIR, exist_ok=True)
    os.makedirs(config.PROCESSED_DIR, exist_ok=True)


def _upload(name, text):
    data = text.encode("utf-8")
    return SimpleNamespace(
        name=name,
        size=len(data),
        getbuffer=lambda: memoryview(data),
    )


def test_duplicate_changed_and_delete_lifecycle(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    first = ingest_uploaded_file(_upload("policy_a.txt", "Policy Category: Leave\nAnnual leave is 18 days per year."))
    assert first["chunk_count"] >= 1

    duplicate = ingest_uploaded_file(_upload("policy_a.txt", "Policy Category: Leave\nAnnual leave is 18 days per year."))
    assert duplicate["duplicate"]

    changed = ingest_uploaded_file(_upload("policy_a.txt", "Policy Category: Leave\nAnnual leave is 20 days per year."))
    assert not changed["duplicate"]
    record = next(item for item in list_documents() if item["name"] == "policy_a.txt")
    assert record["sha256"] != first["sha256"]

    store = vector_store.load_vector_store("test_policies")
    retriever = vector_store.get_retriever(
        store,
        k=10,
        active_document_ids=[record["document_id"]],
    )
    results = retriever.invoke("How many annual leaves?")
    assert results
    assert all(result.metadata["source"] == "policy_a.txt" for result in results)
    assert any("20 days" in result.page_content for result in results)

    assert delete_document("policy_a.txt")
    remaining = retriever.invoke("How many annual leaves?")
    assert remaining == []


def test_active_document_filter_and_conflict(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    ingest_uploaded_file(_upload("document_a.txt", "Policy Category: Leave\nAnnual leave is 18 days per year."))
    ingest_uploaded_file(_upload("document_b.txt", "Policy Category: Leave\nAnnual leave is 20 days per year."))

    records = list_documents()
    by_name = {record["name"]: record for record in records}
    store = vector_store.load_vector_store("test_policies")

    only_b = vector_store.get_retriever(
        store,
        k=10,
        active_document_ids=[by_name["document_b.txt"]["document_id"]],
    )
    b_results = only_b.invoke("How many annual leaves?")
    assert b_results
    assert all("document_b.txt" == result.metadata["source"] for result in b_results)
    assert any("20 days" in result.page_content for result in b_results)

    only_a = vector_store.get_retriever(
        store,
        k=10,
        active_document_ids=[by_name["document_a.txt"]["document_id"]],
    )
    a_results = only_a.invoke("How many annual leaves?")
    assert a_results
    assert all("document_a.txt" == result.metadata["source"] for result in a_results)
    assert any("18 days" in result.page_content for result in a_results)

    both = vector_store.get_retriever(
        store,
        k=10,
        active_document_ids=[
            by_name["document_a.txt"]["document_id"],
            by_name["document_b.txt"]["document_id"],
        ],
    )
    both_results = both.invoke("How many annual leaves?")
    sources = {result.metadata["source"] for result in both_results}
    assert {"document_a.txt", "document_b.txt"} <= sources


def test_failed_ingestion_does_not_activate_document(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    try:
        ingest_uploaded_file(_upload("corrupt.pdf", "not a real pdf"))
        assert False, "corrupt PDF should raise"
    except Exception:
        pass

    records = list_documents()
    failed = next(item for item in records if item["name"] == "corrupt.pdf")
    assert failed["status"] == "failed"
    assert failed["active"] is False
