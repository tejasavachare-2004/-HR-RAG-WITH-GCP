import pytest

from hr_assistant import config, llm


@pytest.fixture(autouse=True)
def clear_provider_cache():
    llm._create_llm.cache_clear()
    yield
    llm._create_llm.cache_clear()


def test_ollama_is_default_and_does_not_require_gemini_key(monkeypatch):
    created = []

    class FakeOllama:
        def __init__(self, **kwargs):
            created.append(kwargs)

    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)
    monkeypatch.setattr(config, "OLLAMA_MODEL", "llama3.1:8b")
    monkeypatch.setattr(llm, "_ollama_tags", lambda: [{"name": "llama3.1:8b"}])
    monkeypatch.setattr("langchain_ollama.ChatOllama", FakeOllama)

    first = llm.get_llm()
    second = llm.get_llm()
    assert first is second
    assert len(created) == 1
    assert created[0]["model"] == "llama3.1:8b"
    assert created[0]["num_ctx"] == config.OLLAMA_NUM_CTX
    assert created[0]["num_predict"] == config.OLLAMA_NUM_PREDICT
    assert created[0]["sync_client_kwargs"]["timeout"] == config.OLLAMA_REQUEST_TIMEOUT


def test_missing_ollama_service_has_actionable_error(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")

    def unavailable():
        raise llm.ProviderConfigurationError("Ollama is not responding.")

    monkeypatch.setattr(llm, "_ollama_tags", unavailable)
    with pytest.raises(llm.ProviderConfigurationError, match="Ollama is not responding"):
        llm.validate_provider()


def test_missing_ollama_model_has_pull_command(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(config, "OLLAMA_MODEL", "llama3.1:8b")
    monkeypatch.setattr(llm, "_ollama_tags", lambda: [{"name": "other-model:latest"}])

    with pytest.raises(llm.ProviderConfigurationError, match="ollama pull llama3.1:8b"):
        llm.validate_provider()


def test_gemini_provider_remains_selectable(monkeypatch):
    import langchain_google_genai

    created = []

    class FakeGemini:
        def __init__(self, **kwargs):
            created.append(kwargs)

    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "unit-test-key")
    monkeypatch.setattr(
        langchain_google_genai,
        "ChatGoogleGenerativeAI",
        FakeGemini,
    )

    model = llm.get_llm()
    assert isinstance(model, FakeGemini)
    assert created[0]["model"] == config.GEMINI_MODEL
    assert created[0]["google_api_key"] == "unit-test-key"
    assert created[0]["retries"] == 0


def test_gemini_requires_key_only_when_selected(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)
    with pytest.raises(llm.ProviderConfigurationError, match="GEMINI_API_KEY"):
        llm.get_llm()


def test_provider_error_formatting_is_explicit(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(config, "OLLAMA_MODEL", "llama3.1:8b")
    assert "ollama pull llama3.1:8b" in llm.provider_error_message(
        RuntimeError("model not found: 404")
    )
    assert "Start the Ollama application" in llm.provider_error_message(
        RuntimeError("connection refused")
    )
