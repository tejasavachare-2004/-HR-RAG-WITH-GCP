import hashlib
import os
from types import SimpleNamespace

import fitz

from hr_assistant import config, tools, vector_store
from hr_assistant.ingestion import (
    _save_document_index,
    active_documents,
    ingest_uploaded_file,
    list_documents,
)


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
    monkeypatch.setattr(config, "QDRANT_COLLECTION_NAME", "annual_leave_policies")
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


def _upload_pdf(name, text):
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), text)
    data = pdf.tobytes()
    pdf.close()
    return SimpleNamespace(
        name=name,
        size=len(data),
        getbuffer=lambda: memoryview(data),
    )


def _install_deterministic_reranker(monkeypatch, seen):
    def rerank(question, candidates, top_n):
        seen.extend(candidates)
        ranked = sorted(
            candidates,
            key=lambda doc: "annual paid leave" in doc.page_content.lower()
            or "annual leave" in doc.page_content.lower(),
            reverse=True,
        )
        return [(doc, 0.99 if index == 0 else 0.8) for index, doc in enumerate(ranked[:top_n])]

    monkeypatch.setattr(tools, "rerank_with_scores", rerank)


def test_annual_paid_leave_retrieves_active_unknown_category_and_cites_source(
    tmp_path,
    monkeypatch,
):
    _setup(tmp_path, monkeypatch)
    ingest_uploaded_file(
        _upload(
            "sample_policy.md",
            "SAMPLE EMPLOYEE POLICY\n"
            "1. Annual Paid Leave\n"
            "Full-time employees receive 20 days of paid annual leave each year.",
        )
    )
    ingest_uploaded_file(
        _upload(
            "holidays_policy.txt",
            "Policy Category: Holidays\n"
            "1. Public Holidays\n"
            "The company observes 12 public holidays per calendar year.",
        )
    )

    seen = []
    _install_deterministic_reranker(monkeypatch, seen)
    search = tools.create_guarded_search_tool(
        vector_store.load_vector_store(config.QDRANT_COLLECTION_NAME)
    )
    result = search.invoke({"question": "How many annual paid leave days are available?"})

    assert [record["name"] for record in active_documents()] == [
        "sample_policy.md",
        "holidays_policy.txt",
    ]
    assert any("20 days of paid annual leave" in doc.page_content for doc in seen)
    assert all(doc.metadata["source"] != "holidays_policy.txt" for doc in seen)
    assert "[Source: sample_policy.md, page: 1]" in result
    assert "20 days of paid annual leave" in result
    assert "holidays_policy.txt" not in result


def test_plural_annual_leaves_from_uploaded_pdf_retrieves_and_cites(
    tmp_path,
    monkeypatch,
):
    _setup(tmp_path, monkeypatch)
    ingest_uploaded_file(
        _upload_pdf(
            "annual_leave_policy.pdf",
            "EMPLOYEE POLICY\n"
            "1. Annual Leave\n"
            "Full-time employees receive 20 days of paid annual leave each year.",
        )
    )

    seen = []

    def rerank_below_previous_floor(question, candidates, top_n):
        seen.extend(candidates)
        return [
            (doc, 0.27 if "20 days of paid annual leave" in doc.page_content else 0.08)
            for doc in candidates[:top_n]
        ]

    monkeypatch.setattr(tools, "rerank_with_scores", rerank_below_previous_floor)
    search = tools.create_guarded_search_tool(
        vector_store.load_vector_store(config.QDRANT_COLLECTION_NAME)
    )
    result = search.invoke({"question": "How many annual leaves?"})

    assert tools._query_categories("How many annual leaves?") == {"Leave"}
    assert any("20 days of paid annual leave" in doc.page_content for doc in seen)
    assert "[Source: annual_leave_policy.pdf, page: 1]" in result
    assert "20 days of paid annual leave" in result


def test_conflicting_active_leave_policies_are_both_retrieved_and_cited(
    tmp_path,
    monkeypatch,
):
    _setup(tmp_path, monkeypatch)
    ingest_uploaded_file(
        _upload(
            "leave_policy_a.txt",
            "Policy Category: Leave\nAnnual paid leave is 18 days per year.",
        )
    )
    ingest_uploaded_file(
        _upload(
            "leave_policy_b.txt",
            "Policy Category: Leave\nAnnual paid leave is 20 days per year.",
        )
    )

    seen = []
    _install_deterministic_reranker(monkeypatch, seen)
    search = tools.create_guarded_search_tool(
        vector_store.load_vector_store(config.QDRANT_COLLECTION_NAME)
    )
    result = search.invoke({"question": "How many annual paid leave days are available?"})

    assert {doc.metadata["source"] for doc in seen} == {
        "leave_policy_a.txt",
        "leave_policy_b.txt",
    }
    assert "[Source: leave_policy_a.txt, page: 1]" in result
    assert "[Source: leave_policy_b.txt, page: 1]" in result
    assert "18 days" in result
    assert "20 days" in result


def test_inactive_leave_document_is_excluded_from_annual_leave_retrieval(
    tmp_path,
    monkeypatch,
):
    _setup(tmp_path, monkeypatch)
    ingest_uploaded_file(
        _upload(
            "active_leave.txt",
            "Policy Category: Leave\nAnnual paid leave is 20 days per year.",
        )
    )
    ingest_uploaded_file(
        _upload(
            "inactive_leave.txt",
            "Policy Category: Leave\nAnnual paid leave is 18 days per year.",
        )
    )
    records = list_documents()
    next(record for record in records if record["name"] == "inactive_leave.txt")[
        "active"
    ] = False
    _save_document_index(records)

    seen = []
    _install_deterministic_reranker(monkeypatch, seen)
    search = tools.create_guarded_search_tool(
        vector_store.load_vector_store(config.QDRANT_COLLECTION_NAME)
    )
    result = search.invoke({"question": "How many annual paid leave days are available?"})

    assert [record["name"] for record in active_documents()] == ["active_leave.txt"]
    assert {doc.metadata["source"] for doc in seen} == {"active_leave.txt"}
    assert "[Source: active_leave.txt, page: 1]" in result
    assert "inactive_leave.txt" not in result
