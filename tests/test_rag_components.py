from langchain_core.documents import Document

from hr_assistant.embeddings import DOCUMENT_PREFIX, QUERY_PREFIX, NomicOllamaEmbeddings
from hr_assistant.reranker import rerank
from hr_assistant.splitter import split_into_chunks


def test_chunk_generation():
    document = Document(
        page_content="Policy Category: Leave\n" + ("Employees receive annual leave. " * 100),
        metadata={"source": "leave.txt", "page": 1, "policy_category": "Leave"},
    )
    chunks = split_into_chunks([document])
    assert chunks
    assert all(chunk.metadata["source"] == "leave.txt" for chunk in chunks)


def test_nomic_uses_required_task_prefixes(monkeypatch):
    embeddings = NomicOllamaEmbeddings("nomic-embed-text", "http://localhost:11434")
    seen = []

    def fake_embed(text):
        seen.append(text)
        return [0.1] * 768

    monkeypatch.setattr(embeddings, "_embed", fake_embed)

    document_vectors = embeddings.embed_documents(["Annual leave policy"])
    query_vector = embeddings.embed_query("How much annual leave?")

    assert seen == [
        f"{DOCUMENT_PREFIX} Annual leave policy",
        f"{QUERY_PREFIX} How much annual leave?",
    ]
    assert len(document_vectors[0]) == len(query_vector) == 768
