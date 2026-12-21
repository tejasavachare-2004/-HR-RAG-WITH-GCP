from types import SimpleNamespace

from langchain_core.documents import Document

from hr_assistant import embeddings, reranker, vector_store
from hr_assistant.pipeline import ask


def test_embedding_and_reranker_models_are_singletons(monkeypatch):
    instances = []

    class Model:
        device = "cpu"

        def __init__(self, model_name, device):
            instances.append((model_name, device))

        def encode(self, texts, normalize_embeddings=True):
            return [[0.1, 0.2] for _ in texts]

    monkeypatch.setattr(embeddings, "SentenceTransformer", Model)
    embeddings._load_model.cache_clear()
    embeddings.get_embeddings_model.cache_clear()
    first = embeddings.get_embeddings_model("test-embed", "cpu")
    second = embeddings.get_embeddings_model("test-embed", "cpu")
    assert first is second
    assert instances == [("test-embed", "cpu")]

    reranker_instances = []

    class CrossEncoderModel:
        def __init__(self, model_name, device):
            reranker_instances.append((model_name, device))

    monkeypatch.setattr(reranker, "CrossEncoder", CrossEncoderModel)
    reranker._load_reranker.cache_clear()
    first_ranker = reranker.get_reranker("test-ranker", "cpu")
    second_ranker = reranker.get_reranker("test-ranker", "cpu")
    assert first_ranker is second_ranker
    assert reranker_instances == [("test-ranker", "cpu")]


def test_qdrant_search_reuses_supplied_embedding(monkeypatch):
    class Embedding:
        def embed_query(self, query):
            raise AssertionError("query was embedded twice")

    point = SimpleNamespace(
        payload={
            "page_content": "Annual leave is 18 days.",
            "metadata": {"source": "leave.txt", "page": 1},
        }
    )
    client = SimpleNamespace(
        query_points=lambda **kwargs: SimpleNamespace(points=[point])
    )
    store = vector_store.LocalVectorStore.__new__(vector_store.LocalVectorStore)
    store.collection_name = "test"
    store.client = client
    store.embeddings = Embedding()

    results = store.similarity_search(
        "How many days?",
        query_embedding=[0.1, 0.2],
    )
    assert results[0].metadata == {"source": "leave.txt", "page": 1}


def test_one_pipeline_request_invokes_agent_once(monkeypatch):
    from hr_assistant import pipeline

    class Cache:
        def __init__(self):
            self.lookup_calls = 0
            self.stored = []

        def lookup_with_embedding(self, question):
            self.lookup_calls += 1
            return None, [0.1, 0.2]

        def store(self, question, answer):
            self.stored.append((question, answer))

    class Agent:
        def __init__(self):
            self.invoke_calls = 0
            self.received_config = None

    agent = Agent()
    cache = Cache()
    message = SimpleNamespace(text="18 days. Source: leave.txt, Page 1.")

    monkeypatch.setattr(pipeline.thread_memory, "input_text_for_screening", lambda *args: "question")
    monkeypatch.setattr(pipeline, "check_input", lambda text: (True, "ok"))
    monkeypatch.setattr(pipeline, "check_output", lambda text: (True, "ok"))

    def invoke_agent(_agent, question, thread_id, query_embedding=None, callbacks=None):
        agent.invoke_calls += 1
        assert query_embedding == [0.1, 0.2]
        assert len(callbacks) == 1
        callback = callbacks[0]
        run_id = "fake-gemini-run"
        callback.on_chat_model_start({}, [], run_id=run_id)
        callback.on_llm_end(None, run_id=run_id)
        return message

    monkeypatch.setattr(pipeline.thread_memory, "invoke_agent", invoke_agent)
    result = ask(agent, cache, "How many annual leave days?")
    assert "18 days" in result
    assert agent.invoke_calls == 1
    assert cache.lookup_calls == 1
    assert cache.stored == [("How many annual leave days?", result)]


def test_search_tool_receives_reused_embedding(monkeypatch):
    from hr_assistant import tools

    document = Document(
        page_content="Annual leave is 18 days.",
        metadata={"source": "leave.txt", "page": 1, "policy_category": "Leave"},
    )
    received = {}

    class Retriever:
        def invoke(self, question, query_embedding=None):
            received["question"] = question
            received["embedding"] = query_embedding
            return [document]

    monkeypatch.setattr(tools, "active_documents", lambda: [{"document_id": "doc-1"}])
    monkeypatch.setattr(tools, "get_retriever", lambda *args, **kwargs: Retriever())
    monkeypatch.setattr(
        tools,
        "rerank_with_scores",
        lambda query, candidates, top_n: [(document, 0.9)],
    )

    search = tools.create_guarded_search_tool(object())
    result = search.invoke(
        {"question": "How many annual leave days?"},
        config={"configurable": {"query_embedding": [0.1, 0.2]}},
    )
    assert received == {
        "question": "How many annual leave days?",
        "embedding": [0.1, 0.2],
    }
    assert "leave.txt, page: 1" in result
    assert "18 days" in result


def test_empty_candidates_do_not_initialize_reranker(monkeypatch):
    monkeypatch.setattr(
        reranker,
        "get_reranker",
        lambda: (_ for _ in ()).throw(AssertionError("reranker should remain unloaded")),
    )
    assert reranker.rerank_with_scores("question", []) == []


def test_gemini_has_bounded_timeout_and_no_retry_loop(monkeypatch):
    from hr_assistant import config, llm
    import langchain_google_genai

    captured = {}

    class FakeGemini:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(langchain_google_genai, "ChatGoogleGenerativeAI", FakeGemini)
    llm._create_llm.cache_clear()
    llm.get_llm()
    assert captured["request_timeout"] == config.GEMINI_REQUEST_TIMEOUT_SECONDS
    assert captured["retries"] == 0
    assert captured["google_api_key"] == "test-key"
