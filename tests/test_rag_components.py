from langchain_core.documents import Document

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
