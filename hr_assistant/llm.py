"""12 · llm - cached, explicitly selected Gemini and local Ollama providers."""

import json
import logging
import urllib.error
import urllib.request
from functools import lru_cache
from urllib.parse import urlparse

from hr_assistant import config

logger = logging.getLogger(__name__)


class ProviderConfigurationError(RuntimeError):
    """The selected provider is unavailable or incorrectly configured."""


def _ollama_tags() -> list[dict]:
    request = urllib.request.Request(
        f"{config.OLLAMA_BASE_URL}/api/tags",
        headers={"Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(
            request,
            timeout=min(config.OLLAMA_REQUEST_TIMEOUT, 5),
        ) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise ProviderConfigurationError(
            "Ollama is not responding at "
            f"{config.OLLAMA_BASE_URL}. Start Ollama and retry; no cloud fallback is configured."
        ) from exc
    except (TimeoutError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ProviderConfigurationError(
            "Ollama did not return a valid response. Check that the local Ollama service is running."
        ) from exc
    models = data.get("models")
    if not isinstance(models, list):
        raise ProviderConfigurationError("Ollama returned an invalid model list.")
    return models


def validate_provider(provider: str | None = None) -> dict[str, str]:
    provider = (provider or config.LLM_PROVIDER).strip().lower()
    if provider == "ollama":
        if config.OLLAMA_NUM_CTX < 512 or config.OLLAMA_NUM_PREDICT < 1:
            raise ProviderConfigurationError(
                "OLLAMA_NUM_CTX must be at least 512 and OLLAMA_NUM_PREDICT must be positive."
            )
        if config.OLLAMA_REQUEST_TIMEOUT < 1:
            raise ProviderConfigurationError("OLLAMA_REQUEST_TIMEOUT must be positive.")
        parsed_url = urlparse(config.OLLAMA_BASE_URL)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ProviderConfigurationError("OLLAMA_BASE_URL must be an absolute HTTP(S) URL.")
        models = _ollama_tags()
        names = {item.get("name") for item in models}
        if config.OLLAMA_MODEL not in names:
            raise ProviderConfigurationError(
                f"Ollama model '{config.OLLAMA_MODEL}' is not installed. "
                f"Run `ollama pull {config.OLLAMA_MODEL}`; the application will not download it automatically."
            )
        return {
            "provider": "ollama",
            "model": config.OLLAMA_MODEL,
            "status": "available",
        }
    if provider == "gemini":
        if not config.GEMINI_API_KEY:
            raise ProviderConfigurationError(
                "GEMINI_API_KEY is missing. Set it in .env to use the Gemini provider."
            )
        return {
            "provider": "gemini",
            "model": config.GEMINI_MODEL,
            "status": "configured",
        }
    raise ProviderConfigurationError(
        f"Unsupported LLM_PROVIDER '{provider}'. Choose 'ollama' or 'gemini'."
    )


def provider_error_message(error: Exception) -> str:
    text = str(error).lower()
    if config.LLM_PROVIDER == "ollama":
        if any(marker in text for marker in ("connection refused", "connecterror", "all connection attempts failed")):
            return (
                "Ollama is not responding. Start the Ollama application and confirm "
                f"it is available at {config.OLLAMA_BASE_URL}."
            )
        if "model" in text and any(marker in text for marker in ("not found", "404", "does not exist")):
            return (
                f"Ollama model '{config.OLLAMA_MODEL}' is not available. "
                f"Run `ollama pull {config.OLLAMA_MODEL}`."
            )
        if any(marker in text for marker in ("timeout", "timed out", "deadline")):
            return (
                f"Ollama did not complete generation within "
                f"{config.OLLAMA_REQUEST_TIMEOUT} seconds. Try again or increase "
                "OLLAMA_REQUEST_TIMEOUT in .env."
            )
        if "json" in text or "decode" in text:
            return "Ollama returned a malformed response. Restart Ollama and retry."
        return "Ollama could not generate a response. Check the local service and model, then retry."

    if "quota" in text or "rate" in text or "429" in text:
        return "Gemini quota or rate limit has been reached. Please wait and retry."
    if "api key" in text or "401" in text or "403" in text:
        return "Gemini rejected the configured API key. Update GEMINI_API_KEY in .env and retry."
    if any(marker in text for marker in ("network", "connection", "timeout", "deadline")):
        return (
            "Gemini did not respond within "
            f"{config.GEMINI_REQUEST_TIMEOUT_SECONDS} seconds. Check your connection and retry."
        )
    return "Gemini is unavailable. Verify GEMINI_API_KEY and GEMINI_MODEL, then retry."


@lru_cache(maxsize=8)
def _create_llm(
    provider: str,
    ollama_base_url: str,
    ollama_model: str,
    ollama_num_ctx: int,
    ollama_num_predict: int,
    ollama_num_gpu: int,
    ollama_timeout: int,
    gemini_model: str,
    gemini_api_key: str | None,
    gemini_timeout: int,
):
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        logger.info("Creating Ollama chat model model=%s", ollama_model)
        return ChatOllama(
            model=ollama_model,
            base_url=ollama_base_url,
            temperature=0.1,
            top_p=0.85,
            repeat_penalty=1.08,
            num_ctx=ollama_num_ctx,
            num_predict=ollama_num_predict,
            num_gpu=ollama_num_gpu,
            keep_alive="5m",
            sync_client_kwargs={"timeout": ollama_timeout},
            async_client_kwargs={"timeout": ollama_timeout},
        )
    if provider == "gemini":
        if not gemini_api_key:
            raise ProviderConfigurationError(
                "GEMINI_API_KEY is missing. Set it in .env to use the Gemini provider."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        logger.info("Creating Gemini chat model model=%s", gemini_model)
        return ChatGoogleGenerativeAI(
            model=gemini_model,
            google_api_key=gemini_api_key,
            temperature=0,
            request_timeout=gemini_timeout,
            retries=0,
        )
    raise ProviderConfigurationError(
        f"Unsupported LLM_PROVIDER '{provider}'. Choose 'ollama' or 'gemini'."
    )


def get_llm(provider: str | None = None):
    selected = (provider or config.LLM_PROVIDER).strip().lower()
    if selected == "ollama":
        validate_provider(selected)
    elif selected == "gemini":
        if not config.GEMINI_API_KEY:
            raise ProviderConfigurationError(
                "GEMINI_API_KEY is missing. Set it in .env to use the Gemini provider."
            )
    else:
        raise ProviderConfigurationError(
            f"Unsupported LLM_PROVIDER '{selected}'. Choose 'ollama' or 'gemini'."
        )

    return _create_llm(
        selected,
        config.OLLAMA_BASE_URL,
        config.OLLAMA_MODEL,
        config.OLLAMA_NUM_CTX,
        config.OLLAMA_NUM_PREDICT,
        config.OLLAMA_NUM_GPU,
        config.OLLAMA_REQUEST_TIMEOUT,
        config.GEMINI_MODEL,
        config.GEMINI_API_KEY if selected == "gemini" else None,
        config.GEMINI_REQUEST_TIMEOUT_SECONDS,
    )
